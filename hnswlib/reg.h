#pragma once

#include "visited_list_pool.h"
#include "hnswlib.h"
#include "predicate_map.h"
#include <atomic>
#include <random>
#include <stdlib.h>
#include <assert.h>
#include <unordered_set>
#include <list>
#include <memory>
#include <chrono>

namespace hnswlib {
typedef unsigned int tableint;
typedef unsigned int linklistsizeint;

template<typename dist_t>
class Navix : public AlgorithmInterface<dist_t> {
 public:
    static const tableint MAX_LABEL_OPERATION_LOCKS = 65536;
    static const unsigned char DELETE_MARK = 0x01;

    size_t max_elements_{0};
    mutable std::atomic<size_t> cur_element_count{0};
    size_t size_data_per_element_{0};
    size_t size_links_per_element_{0};
    mutable std::atomic<size_t> num_deleted_{0};
    size_t M_{0};
    size_t maxM_{0};
    size_t maxM0_{0};
    size_t ef_construction_{0};
    size_t ef_{ 0 };

    double mult_{0.0}, revSize_{0.0};
    int maxlevel_{0};

    std::unique_ptr<VisitedListPool> visited_list_pool_{nullptr};

    mutable std::vector<std::mutex> label_op_locks_;

    std::mutex global;
    std::vector<std::mutex> link_list_locks_;

    tableint enterpoint_node_{0};

    size_t size_links_level0_{0};
    size_t offsetData_{0}, offsetLevel0_{0}, label_offset_{ 0 };

    char *data_level0_memory_{nullptr};
    char **linkLists_{nullptr};
    std::vector<int> element_levels_; 

    mutable PredicateBitmap filter_;

    size_t data_size_{0};

    DISTFUNC<dist_t> fstdistfunc_;
    void *dist_func_param_{nullptr};

    mutable std::mutex label_lookup_lock;  // lock for label_lookup_
    std::unordered_map<labeltype, tableint> label_lookup_;

    std::default_random_engine level_generator_;
    std::default_random_engine update_probability_generator_;

    mutable std::atomic<long> metric_distance_computations{0};
    mutable std::atomic<long> metric_hops{0};
    mutable std::atomic<long> metric_expansions{0};
    mutable std::atomic<long long> metric_expansion_time_us{0};
    mutable std::atomic<long long> metric_distance_time_us{0};

    bool allow_replace_deleted_ = false;  

    std::mutex deleted_elements_lock;  
    std::unordered_set<tableint> deleted_elements;  

    Navix(SpaceInterface<dist_t> *s) {
    }


    Navix(
        SpaceInterface<dist_t> *s,
        const std::string &location,
        bool nmslib = false,
        size_t max_elements = 0,
        bool allow_replace_deleted = false)
        : allow_replace_deleted_(allow_replace_deleted) {
        loadIndex(location, s, max_elements);
    }


    Navix(
        SpaceInterface<dist_t> *s,
        size_t max_elements,
        size_t M = 16,
        size_t ef_construction = 200,
        size_t random_seed = 100,
        bool allow_replace_deleted = false)
        : label_op_locks_(MAX_LABEL_OPERATION_LOCKS),
            link_list_locks_(max_elements),
            element_levels_(max_elements),
            allow_replace_deleted_(allow_replace_deleted) {
        max_elements_ = max_elements;
        num_deleted_ = 0;
        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();
        if ( M <= 10000 ) {
            M_ = M;
        } else {
            HNSWERR << "warning: M parameter exceeds 10000 which may lead to adverse effects." << std::endl;
            HNSWERR << "         Cap to 10000 will be applied for the rest of the processing." << std::endl;
            M_ = 10000;
        }
        maxM_ = M_;
        maxM0_ = M_ * 4;
        ef_construction_ = std::max(ef_construction, M_);
        ef_ = 10;

        level_generator_.seed(random_seed);
        update_probability_generator_.seed(random_seed + 1);

        size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
        size_data_per_element_ = size_links_level0_ + data_size_ + sizeof(labeltype);
        offsetData_ = size_links_level0_;
        label_offset_ = size_links_level0_ + data_size_;
        offsetLevel0_ = 0;

        data_level0_memory_ = (char *) malloc(max_elements_ * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            throw std::runtime_error("Not enough memory");

        cur_element_count = 0;

        visited_list_pool_ = std::unique_ptr<VisitedListPool>(new VisitedListPool(1, max_elements));

        enterpoint_node_ = -1;
        maxlevel_ = -1;

        linkLists_ = (char **) malloc(sizeof(void *) * max_elements_);
        if (linkLists_ == nullptr)
            throw std::runtime_error("Not enough memory: HierarchicalNSW failed to allocate linklists");
        size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);
        mult_ = 1 / log(1.0 * M_);
        revSize_ = 1.0 / mult_;
    }


    ~Navix() {
        clear();
    }

    void clear() {
        free(data_level0_memory_);
        data_level0_memory_ = nullptr;
        for (tableint i = 0; i < cur_element_count; i++) {
            if (element_levels_[i] > 0)
                free(linkLists_[i]);
        }
        free(linkLists_);
        linkLists_ = nullptr;
        cur_element_count = 0;
        visited_list_pool_.reset(nullptr);
    }

    void preFilter(BaseFilterFunctor* isIdAllowed = nullptr) {
        filter_.resize(cur_element_count);
        for(tableint i = 0;i<cur_element_count;i++) {
            if((!isIdAllowed) || (*isIdAllowed)(getExternalLabel(i))){
                filter_.set(i);
            }
        }
    }

    struct CompareByFirst {
        constexpr bool operator()(std::pair<dist_t, tableint> const& a,
            std::pair<dist_t, tableint> const& b) const noexcept {
            return a.first < b.first;
        }
    };


    void setEf(size_t ef) {
        ef_ = ef;
    }

    long getMetricDistanceComputations() const {
        return metric_distance_computations.load();
    }

    long getMetricHops() const {
        return metric_hops.load();
    }

    long getMetricExpansions() const {
        return metric_expansions.load();
    }

    long long getMetricExpansionTimeUs() const {
        return metric_expansion_time_us.load();
    }

    long long getMetricDistanceTimeUs() const {
        return metric_distance_time_us.load();
    }

    void resetMetrics() const {
        metric_distance_computations.store(0);
        metric_hops.store(0);
        metric_expansions.store(0);
        metric_expansion_time_us.store(0);
        metric_distance_time_us.store(0);
    }


    inline std::mutex& getLabelOpMutex(labeltype label) const {
       
        size_t lock_id = label & (MAX_LABEL_OPERATION_LOCKS - 1);
        return label_op_locks_[lock_id];
    }


    inline labeltype getExternalLabel(tableint internal_id) const {
        labeltype return_label;
        memcpy(&return_label, (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), sizeof(labeltype));
        return return_label;
    }


    inline void setExternalLabel(tableint internal_id, labeltype label) const {
        memcpy((data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_), &label, sizeof(labeltype));
    }


    inline labeltype *getExternalLabeLp(tableint internal_id) const {
        return (labeltype *) (data_level0_memory_ + internal_id * size_data_per_element_ + label_offset_);
    }


    inline char *getDataByInternalId(tableint internal_id) const {
        return (data_level0_memory_ + internal_id * size_data_per_element_ + offsetData_);
    }


    int getRandomLevel(double reverse_size) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int) r;
    }

    size_t getMaxElements() {
        return max_elements_;
    }

    size_t getCurrentElementCount() {
        return cur_element_count;
    }

    size_t getDeletedCount() {
        return num_deleted_;
    }

    typedef std::array<tableint, 16384> node_array_t;

    void add_rangdom_filtered(
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>& top_candidates,
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>& candidates,
    VisitedList *vl,
    dist_t& lower_bound,
    int ef,
    int num,
    const void *data_point
    )const {
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;
        int count = 0;
        for(int i = 0;i < cur_element_count;i++) {
            if(filter_.check(i)) {
                dist_t dist = fstdistfunc_(data_point,getDataByInternalId(i), dist_func_param_);
                if(top_candidates.size() < ef || dist < lower_bound) {
                    top_candidates.emplace(dist,i);
                    candidates.emplace(-dist,i);
                    if(top_candidates.size() > ef) {
                        top_candidates.pop();
                    }
                    lower_bound = top_candidates.top().first;
                }
                count ++;
                visited_array[count] = visited_array_tag;
            }
            if(count >= num) {
                break;
            }
        }
    }

    void batch_compute_distance(
        node_array_t &node,
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &candidates,
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int &size,
        size_t &ef,
        dist_t &lower_bound,
        const void *data_point,
        int &accepted,
        bool collect_metrics = false
        ) const {
        if (collect_metrics) {
            auto dist_start = std::chrono::high_resolution_clock::now();
            for(int i = 0;i<size;i++) {
                dist_t dist = fstdistfunc_(data_point,getDataByInternalId(node[i]),dist_func_param_);
                if(top_candidates.size() < ef || dist < lower_bound) {
                    accepted ++;
                    top_candidates.emplace(dist,node[i]);
                    candidates.emplace(-dist,node[i]);
                    if(top_candidates.size() > ef) {
                        top_candidates.pop();
                    }
                    lower_bound = top_candidates.top().first;
                }
            }
            auto dist_end = std::chrono::high_resolution_clock::now();
            metric_distance_time_us += std::chrono::duration_cast<std::chrono::microseconds>(dist_end - dist_start).count();
        } else {
            for(int i = 0;i<size;i++) {
                dist_t dist = fstdistfunc_(data_point,getDataByInternalId(node[i]),dist_func_param_);
                if(top_candidates.size() < ef || dist < lower_bound) {
                    accepted ++;
                    top_candidates.emplace(dist,node[i]);
                    candidates.emplace(-dist,node[i]);
                    if(top_candidates.size() > ef) {
                        top_candidates.pop();
                    }
                    lower_bound = top_candidates.top().first;
                }
            }
        }
    }

    template <bool bare_bone_search = true, bool collect_metrics = true>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerOneHop(const std::vector<tableint>& entry_points,
    const void *data_point,
    size_t ef,
    bool add_random,
    BaseSearchStopCondition<dist_t>* stop_condition = nullptr) const {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

        dist_t lowerBound = std::numeric_limits<dist_t>::max();
        if(add_random) {
            add_rangdom_filtered(top_candidates,candidate_set,vl,lowerBound,ef,10,data_point);
        }

        for(const auto &ep_id : entry_points) {
            if(visited_array[ep_id] == visited_array_tag) continue;
            visited_array[ep_id] = visited_array_tag;

            char* ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);

            if(filter_.check(ep_id)) {
                top_candidates.emplace(dist, ep_id);

                if (!bare_bone_search && stop_condition) {
                    stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
                }

                if (top_candidates.size() > ef) {
                    if (!bare_bone_search && stop_condition) {
                        while(stop_condition->should_remove_extra()) {
                            tableint id = top_candidates.top().second;
                            stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id), top_candidates.top().first);
                            top_candidates.pop();
                        }
                    } else {
                        top_candidates.pop();
                    }
                }

                if (!top_candidates.empty()) {
                    lowerBound = top_candidates.top().first;
                }
            }

            candidate_set.emplace(-dist, ep_id);
        }

        node_array_t node_array;
        int n_size = 0;
        int n_step = 0;
        int accepted = 0;

        while(!candidate_set.empty()) {
            n_size = 0;
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t cur_dist = -current_node_pair.first;
            candidate_set.pop();
            tableint current_node_id = current_node_pair.second;
            int *data;
            size_t size;
            if (collect_metrics) {
                auto exp_start = std::chrono::high_resolution_clock::now();
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
                auto exp_end = std::chrono::high_resolution_clock::now();
                metric_expansion_time_us += std::chrono::duration_cast<std::chrono::microseconds>(exp_end - exp_start).count();
                metric_hops++;
                metric_expansions++;
            } else {
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
            }

            if(cur_dist > lowerBound && top_candidates.size() == ef) {
                break;
            }

            for(int i = 1;i<=size;i++) {
                tableint candidate_id = data[i];
                if(visited_array[candidate_id] != visited_array_tag && filter_.check(candidate_id)) {
                    visited_array[candidate_id] = visited_array_tag;
                    node_array[n_size ++] = candidate_id;
                }
            }

            metric_distance_computations += n_size;
            batch_compute_distance(node_array,candidate_set,top_candidates,n_size,ef,lowerBound,data_point,accepted,collect_metrics);
        }
        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }

    template <bool bare_bone_search = true, bool collect_metrics = true>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerDirected(const std::vector<tableint>& entry_points,
    const void *data_point,
    size_t ef,
    bool add_random,
    BaseSearchStopCondition<dist_t>* stop_condition = nullptr) const {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
        dist_t lowerBound = std::numeric_limits<dist_t>::max();

        if(add_random) {
            add_rangdom_filtered(top_candidates,candidate_set,vl,lowerBound,ef,10,data_point);
        }
        for(const auto &ep_id : entry_points) {
            if(visited_array[ep_id] == visited_array_tag) continue;
            visited_array[ep_id] = visited_array_tag;

            char* ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);

            if(filter_.check(ep_id)) {
                top_candidates.emplace(dist, ep_id);

                if (!bare_bone_search && stop_condition) {
                    stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
                }

                if (top_candidates.size() > ef) {
                    if (!bare_bone_search && stop_condition) {
                        while(stop_condition->should_remove_extra()) {
                            tableint id = top_candidates.top().second;
                            stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id), top_candidates.top().first);
                            top_candidates.pop();
                        }
                    } else {
                        top_candidates.pop();
                    }
                }

                if (!top_candidates.empty()) {
                    lowerBound = top_candidates.top().first;
                }
            }

            candidate_set.emplace(-dist, ep_id);
        }

        node_array_t node_array;
        int n_size = 0;
        int n_step = 0;
        while(!candidate_set.empty()) {

            int accepted = 0;
            int num_found = 0;

            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t cur_dist = -current_node_pair.first;
            candidate_set.pop();
            tableint current_node_id = current_node_pair.second;
            int *data;
            size_t size;
            if (collect_metrics) {
                auto exp_start = std::chrono::high_resolution_clock::now();
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
                auto exp_end = std::chrono::high_resolution_clock::now();
                metric_expansion_time_us += std::chrono::duration_cast<std::chrono::microseconds>(exp_end - exp_start).count();
                metric_hops++;
                metric_expansions++;
            } else {
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
            }

            if(cur_dist > lowerBound && top_candidates.size() == ef) {
                break;
            }

            n_step ++;
            int total = 0;

            int visited_set_size = 0;
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> nbrs_to_explore;
            for(int i = 1;i<=size;i++) {
                int candidate_id = data[i];
                bool is_filtered = filter_.check(candidate_id);
                if(is_filtered) {
                    visited_set_size ++;
                }
                if(visited_array[candidate_id] == visited_array_tag) {
                    continue;
                }
                dist_t dist;
                if (collect_metrics) {
                    auto dist_start = std::chrono::high_resolution_clock::now();
                    dist = fstdistfunc_(data_point, getDataByInternalId(candidate_id), dist_func_param_);
                    auto dist_end = std::chrono::high_resolution_clock::now();
                    metric_distance_time_us += std::chrono::duration_cast<std::chrono::microseconds>(dist_end - dist_start).count();
                } else {
                    dist = fstdistfunc_(data_point, getDataByInternalId(candidate_id), dist_func_param_);
                }
                if(is_filtered) {
                    visited_array[candidate_id] = visited_array_tag;
                    if(top_candidates.size() < ef || dist < lowerBound) {

                        accepted ++;
                        top_candidates.emplace(dist,candidate_id);
                        candidate_set.emplace(-dist,candidate_id);
                        if(top_candidates.size() > ef) {
                            top_candidates.pop();
                        }
                        lowerBound = top_candidates.top().first;
                    }
                }
                nbrs_to_explore.emplace(-dist, candidate_id);
            }

            while(!nbrs_to_explore.empty()) {

                auto nbr = nbrs_to_explore.top();
                nbrs_to_explore.pop();
                if(visited_set_size >= size) {
                    break;
                }
                if(visited_array[nbr.second] == visited_array_tag) continue;
                visited_array[nbr.second] = visited_array_tag;

                int *ex_data;
                size_t ex_size;
                if (collect_metrics) {
                    auto exp_start = std::chrono::high_resolution_clock::now();
                    ex_data = (int *) get_linklist0(nbr.second);
                    ex_size = getListCount((linklistsizeint*)ex_data);
                    auto exp_end = std::chrono::high_resolution_clock::now();
                    metric_expansion_time_us += std::chrono::duration_cast<std::chrono::microseconds>(exp_end - exp_start).count();
                    metric_hops++;
                    metric_expansions++;
                } else {
                    ex_data = (int *) get_linklist0(nbr.second);
                    ex_size = getListCount((linklistsizeint*)ex_data);
                }
                for(int j = 1;j<= ex_size;j++) {
                    int ex_id = ex_data[j];
                    if(filter_.check(ex_id)) {
                        num_found ++;
                        visited_set_size ++;
                    }
                    if(visited_array[ex_id] != visited_array_tag && filter_.check(ex_id)) {
                        visited_array[ex_id] = visited_array_tag;
                        node_array[n_size ++] = ex_id;
                    }
                }
            }
            metric_distance_computations += n_size;
            batch_compute_distance(node_array,candidate_set,top_candidates,n_size,ef,lowerBound,data_point,accepted,collect_metrics);
            n_size = 0;
        }

        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }

    template <bool bare_bone_search = true, bool collect_metrics = true>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerTwoHop(const std::vector<tableint>& entry_points,
    const void *data_point,
    size_t ef,
    bool add_random,
    BaseFilterFunctor* isIdAllowed = nullptr,
    BaseSearchStopCondition<dist_t>* stop_condition = nullptr) const {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
        dist_t lowerBound = std::numeric_limits<dist_t>::max();
        if(add_random) {
            add_rangdom_filtered(top_candidates,candidate_set,vl,lowerBound,ef,10,data_point);
        }
        for(const auto &ep_id : entry_points) {
            if(visited_array[ep_id] == visited_array_tag) continue;
            visited_array[ep_id] = visited_array_tag;

            char* ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);

            if(filter_.check(ep_id)) {
                top_candidates.emplace(dist, ep_id);

                if (!bare_bone_search && stop_condition) {
                    stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
                }

                if (top_candidates.size() > ef) {
                    if (!bare_bone_search && stop_condition) {
                        while(stop_condition->should_remove_extra()) {
                            tableint id = top_candidates.top().second;
                            stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id), top_candidates.top().first);
                            top_candidates.pop();
                        }
                    } else {
                        top_candidates.pop();
                    }
                }

                if (!top_candidates.empty()) {
                    lowerBound = top_candidates.top().first;
                }
            }

            candidate_set.emplace(-dist, ep_id);
        }
        node_array_t node_array;
        int n_size = 0;

        int n_step = 0;


        while(!candidate_set.empty()) {

            int num_found = 0;
            bool keep = true;

            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t cur_dist = -current_node_pair.first;
            candidate_set.pop();
            tableint current_node_id = current_node_pair.second;
            int *data;
            size_t size;
            if (collect_metrics) {
                auto exp_start = std::chrono::high_resolution_clock::now();
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
                auto exp_end = std::chrono::high_resolution_clock::now();
                metric_expansion_time_us += std::chrono::duration_cast<std::chrono::microseconds>(exp_end - exp_start).count();
                metric_hops++;
                metric_expansions++;
            } else {
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
            }

            if(cur_dist > lowerBound && top_candidates.size() == ef) {
                break;
            }

            n_step ++;
            int total = 0;

            for(int i = 1;i<=size;i++) {
                int candidate_id = *(data + i);

                total ++;

                if(filter_.check(candidate_id)) {
                    num_found ++;
                }

                if(visited_array[candidate_id] != visited_array_tag && filter_.check(candidate_id)) {
                    visited_array[candidate_id] = visited_array_tag;
                    node_array[n_size ++] = candidate_id;

                }
                int *ex_data;
                size_t ex_size;
                if (collect_metrics) {
                    auto exp_start = std::chrono::high_resolution_clock::now();
                    ex_data = (int *) get_linklist0(candidate_id);
                    ex_size = getListCount((linklistsizeint*)ex_data);
                    auto exp_end = std::chrono::high_resolution_clock::now();
                    metric_expansion_time_us += std::chrono::duration_cast<std::chrono::microseconds>(exp_end - exp_start).count();
                    metric_hops++;
                    metric_expansions++;
                } else {
                    ex_data = (int *) get_linklist0(candidate_id);
                    ex_size = getListCount((linklistsizeint*)ex_data);
                }

                if(num_found >= 2 * M_) {
                    //keep = false;
                    // break;
                }

                for(int j = 1;j<=ex_size && keep;j++) {

                    total ++;

                    int ex_id = *(ex_data + j);

                    if(filter_.check(ex_id)) {
                        num_found ++;
                    }

                    if(visited_array[ex_id] != visited_array_tag && filter_.check(ex_id)) {
                        visited_array[ex_id] = visited_array_tag;
                        node_array[n_size ++] = ex_id;
                    }

                    if(num_found >= 2 * M_) {
                        // keep = false;
                        // break;
                    }
                }
            }
            metric_distance_computations += n_size;
            int accepted = 0;
            batch_compute_distance(node_array,candidate_set,top_candidates,n_size,ef,lowerBound,data_point,accepted,collect_metrics);
            n_size = 0;
        }
        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }

    inline void bfs_expand_direction_fast(
        tableint ep,
        vl_type* visited_array_global,
        vl_type visited_array_tag_global,
        vl_type* scratch_visited,
        vl_type scratch_tag,
        node_array_t& node_array,
        int& n_size,
        int max_n_size
    ) const {
        // 这里的队列大小设为 M_*2 足够，因为原代码有 cnt > 2*M_ 的限制
        tableint q_buf[64];
        int q_head = 0;
        int q_tail = 0;

        q_buf[q_tail++] = ep;
        scratch_visited[ep] = scratch_tag;

        if (filter_.check(ep)) {
            if (n_size < max_n_size) node_array[n_size++] = ep;
        }

        int cnt = 0;
        int res_count = 0;

        while (q_head < q_tail) {
            // 原逻辑退出条件
            if (res_count > 3 && cnt > 2 * (int)M_) break;

            tableint cur = q_buf[q_head++];
            int* data = (int*)get_linklist0(cur);
            size_t size = getListCount((linklistsizeint*)data);

            // 预取邻居数据
            _mm_prefetch((const char*)(data + 1), _MM_HINT_T0);

            for (size_t i = 1; i <= size; ++i) {
                cnt++;
                tableint v = *(data + i);

                if (scratch_visited[v] == scratch_tag) continue;
                scratch_visited[v] = scratch_tag;

                // 只有在队列未溢出时加入
                if (q_tail < 64) {
                    q_buf[q_tail++] = v;
                }

                if (filter_.check(v) && visited_array_global[v] != visited_array_tag_global) {
                    visited_array_global[v] = visited_array_tag_global;
                    if (n_size < max_n_size) {
                        node_array[n_size++] = v;
                        res_count++;
                    }
                }
            }
        }
    }

    template <bool bare_bone_search = true, bool collect_metrics = true>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerMultiDirection(const std::vector<tableint>& entry_points,
                                  const void* data_point,
                                  size_t ef,
                                  bool add_random,
                                  BaseFilterFunctor* isIdAllowed = nullptr,
                                  BaseSearchStopCondition<dist_t>* stop_condition = nullptr) const {

        // 获取主访问标记列表
        VisitedList* vl = visited_list_pool_->getFreeVisitedList();
        vl_type* visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        // 获取用于 BFS 的辅助访问标记列表，避免在循环内获取
        VisitedList* vl_scratch = visited_list_pool_->getFreeVisitedList();
        vl_type* scratch_visited = vl_scratch->mass;
        vl_type scratch_tag = vl_scratch->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

        dist_t lowerBound = std::numeric_limits<dist_t>::max();

        if (add_random) {
            add_rangdom_filtered(top_candidates, candidate_set, vl, lowerBound, ef, 10, data_point);
        }

        for (const auto& ep_id : entry_points) {
            if (visited_array[ep_id] == visited_array_tag) continue;
            visited_array[ep_id] = visited_array_tag;

            char* ep_data = getDataByInternalId(ep_id);
            _mm_prefetch(ep_data, _MM_HINT_T0);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);

            if (filter_.check(ep_id)) {
                top_candidates.emplace(dist, ep_id);
                if (top_candidates.size() > ef) {
                    top_candidates.pop();
                }
                if (!top_candidates.empty()) lowerBound = top_candidates.top().first;
            }
            candidate_set.emplace(-dist, ep_id);
        }

        node_array_t node_array;
        const int MAX_NODE_ARRAY = 1024;

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t cur_dist = -current_node_pair.first;

            if (cur_dist > lowerBound && top_candidates.size() >= ef) {
                break;
            }
            candidate_set.pop();

            tableint current_node_id = current_node_pair.second;
            int* data = (int*)get_linklist0(current_node_id);
            size_t size = getListCount((linklistsizeint*)data);

            int n_size = 0;

            for (size_t i = 1; i <= size; i++) {
                tableint candidate_id = *(data + i);
                if (visited_array[candidate_id] == visited_array_tag) {
                    continue;
                }


                scratch_tag++;
                if (scratch_tag == 0) {
                    memset(scratch_visited, 0, max_elements_ * sizeof(vl_type));
                    scratch_tag = 1;
                }

                visited_array[candidate_id] = visited_array_tag;


                bfs_expand_direction_fast(
                    candidate_id,
                    visited_array,
                    visited_array_tag,
                    scratch_visited,
                    scratch_tag,
                    node_array,
                    n_size,
                    MAX_NODE_ARRAY
                );
            }


            if (n_size > 0) {
                int accepted = 0;
                batch_compute_distance(node_array, candidate_set, top_candidates, n_size, ef, lowerBound, data_point, accepted);
            }
        }


        vl_scratch->curV = scratch_tag;
        visited_list_pool_->releaseVisitedList(vl_scratch);
        visited_list_pool_->releaseVisitedList(vl);

        return top_candidates;
    }

        template <bool bare_bone_search = true, bool collect_metrics = true>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerDirectedABS(
        const std::vector<tableint>& entry_points,
        const void *data_point,
        size_t ef,
        float gamma,
        bool add_random) const {

        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;
        dist_t lowerBound = std::numeric_limits<dist_t>::max();

        // 1. 初始化入口点
        for (const auto &ep_id : entry_points) {
            if (visited_array[ep_id] == visited_array_tag) continue;
            visited_array[ep_id] = visited_array_tag;

            char* ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);

            if (filter_.check(ep_id)) {
                top_candidates.emplace(dist, ep_id);
                if (top_candidates.size() > ef) top_candidates.pop();
                if (!top_candidates.empty()) lowerBound = top_candidates.top().first;
            }
            candidate_set.emplace(-dist, ep_id);
        }

        std::vector<tableint> node_array;
        node_array.reserve(ef * 2);

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t cur_dist = -current_node_pair.first;
            candidate_set.pop();

            if (top_candidates.size() >= ef && cur_dist > (1.0f + gamma) * lowerBound) {
                break;
            }

            tableint current_node_id = current_node_pair.second;
            int *data = (int *)get_linklist0(current_node_id);
            size_t size = getListCount((linklistsizeint*)data);
            if (collect_metrics) metric_hops++;

            int visited_set_size = 0;
            std::priority_queue<std::pair<dist_t, tableint>> nbrs_to_explore;

            for (size_t i = 1; i <= size; i++) {
                tableint candidate_id = data[i];
                bool is_filtered = filter_.check(candidate_id);
                if (is_filtered) visited_set_size++;

                if (visited_array[candidate_id] == visited_array_tag) continue;

                dist_t dist = fstdistfunc_(data_point, getDataByInternalId(candidate_id), dist_func_param_);

                if (top_candidates.size() < ef || dist < (1.0f + gamma) * lowerBound) {
                    visited_array[candidate_id] = visited_array_tag;
                    if (is_filtered) {
                        top_candidates.emplace(dist, candidate_id);
                        if (top_candidates.size() > ef) top_candidates.pop();
                        lowerBound = top_candidates.top().first;
                    }
                    candidate_set.emplace(-dist, candidate_id);
                }

                nbrs_to_explore.emplace(-dist, candidate_id);
            }

            while (!nbrs_to_explore.empty() && visited_set_size < size) {
                auto nbr = nbrs_to_explore.top();
                nbrs_to_explore.pop();

                tableint bridge_id = nbr.second;
                int *ex_data = (int *)get_linklist0(bridge_id);
                size_t ex_size = getListCount((linklistsizeint*)ex_data);

                for (size_t j = 1; j <= ex_size; j++) {
                    tableint ex_id = ex_data[j];
                    if (filter_.check(ex_id)) {
                        visited_set_size++;
                        if (visited_array[ex_id] != visited_array_tag) {
                            visited_array[ex_id] = visited_array_tag;
                            node_array.push_back(ex_id);
                        }
                    }
                }
            }

            for (tableint ex_node_id : node_array) {
                dist_t d_ex = fstdistfunc_(data_point, getDataByInternalId(ex_node_id), dist_func_param_);
                if (top_candidates.size() < ef || d_ex < (1.0f + gamma) * lowerBound) {
                    top_candidates.emplace(d_ex, ex_node_id);
                    candidate_set.emplace(-d_ex, ex_node_id);
                    if (top_candidates.size() > ef) top_candidates.pop();
                    lowerBound = top_candidates.top().first;
                }
            }
            node_array.clear();
            if (collect_metrics) metric_distance_computations += size;
        }

        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }

    void ReinforceOutliers(float outlier_ratio) {
        size_t count = cur_element_count.load();
        if (count == 0) return;

        std::vector<int> in_degrees_1hop(count, 0);
        for (tableint i = 0; i < count; i++) {
            if (isMarkedDeleted(i)) continue;
            linklistsizeint *ll = get_linklist0(i);
            int size = getListCount(ll);
            if (size == 0) continue;

            tableint *datal = (tableint *)(ll + 1);
            for (int j = 0; j < size; j++) {
                tableint v = datal[j];
                if (v < count) in_degrees_1hop[v]++;
            }
        }

        std::vector<int> in_degrees_2hop(count, 0);
        for (tableint i = 0; i < count; i++) {
            if (isMarkedDeleted(i)) continue;
            linklistsizeint *ll = get_linklist0(i);
            int size = getListCount(ll);
            if (size == 0) continue;

            tableint *datal = (tableint *)(ll + 1);
            for (int j = 0; j < size; j++) {
                tableint v = datal[j];
                if (v < count) {
                    in_degrees_2hop[v] += in_degrees_1hop[i];
                }
            }
        }

        double avg_in_degree_2hop = 0;
        size_t valid_node_count = 0;
        for (tableint i = 0; i < count; i++) {
            if (isMarkedDeleted(i)) continue;
            valid_node_count++;
            avg_in_degree_2hop += ((double)in_degrees_2hop[i] - avg_in_degree_2hop) / valid_node_count;
        }

        if (valid_node_count == 0) return;

        int target_avg = (int)std::ceil(avg_in_degree_2hop);
        size_t num_to_fix = (size_t)(valid_node_count * outlier_ratio);

        std::priority_queue<std::pair<int, tableint>> max_heap;

        for (tableint i = 0; i < count; i++) {
            if (isMarkedDeleted(i)) continue;

            if (in_degrees_2hop[i] < target_avg) {
                if (max_heap.size() < num_to_fix) {
                    max_heap.push({in_degrees_2hop[i], i});
                } else if (in_degrees_2hop[i] < max_heap.top().first) {
                    max_heap.pop();
                    max_heap.push({in_degrees_2hop[i], i});
                }
            }
        }

        std::cout << "Average 2-hop In-degree: " << target_avg
                  << ", Nodes to reinforce: " << max_heap.size() << std::endl;
        int cnt = 0;
        while (!max_heap.empty()) {
            tableint target = max_heap.top().second;
            int current_in_2hop = max_heap.top().first;
            max_heap.pop();

            cnt++;
            int needed = target_avg - current_in_2hop;

            bool full = false;
            bool no_node = false;
            int edge_added = 0;
            if (needed > 0) {
                ReinforceNode(target, 20, full, no_node,edge_added);
                //std::cout << "check the node: " << edge_added << std::endl;
            }
        }
    }

    void ReinforceNode(tableint t, int needed_count,bool &full,bool &no_node,int& edge_added) {

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
        candidates = searchBaseLayer(t, getDataByInternalId(t), 0);

        //getNeighborsByHeuristic2(candidates, 4 * M_);
        // std::cout << candidates.size() << std::endl;
        std::vector<tableint> selected;
        while (!candidates.empty()) {
            if(candidates.top().second == t) {
                candidates.pop();
                continue;
            }
            selected.push_back(candidates.top().second);
            candidates.pop();
        }
        //std::cout << selected.size() << std::endl;
        std::reverse(selected.begin(), selected.end());


        for (auto parent_id : selected) {
            if (edge_added >= needed_count) {
                full = true;
                break;
            }
            if (parent_id == t) continue;


            linklistsizeint *ll = get_linklist0(parent_id);
            unsigned short int size = getListCount(ll);
            tableint *datal = (tableint *)(ll + 1);

            bool already_connected = false;
            for (int i = 0; i < size; i++) {
                if (datal[i] == t) {
                    already_connected = true;
                    break;
                }
            }

            if (!already_connected && size < maxM0_) {
                datal[size] = t;
                setListCount(ll, size + 1);
                edge_added++;
            }
        }
        if(edge_added == 0) {
            no_node = true;
        }
    }

    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayer(tableint ep_id, const void *data_point, int layer) {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;

        dist_t lowerBound;
        if (!isMarkedDeleted(ep_id)) {
            dist_t dist = fstdistfunc_(data_point, getDataByInternalId(ep_id), dist_func_param_);
            top_candidates.emplace(dist, ep_id);
            lowerBound = dist;
            candidateSet.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidateSet.emplace(-lowerBound, ep_id);
        }
        visited_array[ep_id] = visited_array_tag;

        while (!candidateSet.empty()) {
            std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
            if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_) {
                break;
            }
            candidateSet.pop();

            tableint curNodeNum = curr_el_pair.second;

            std::unique_lock <std::mutex> lock(link_list_locks_[curNodeNum]);

            int *data;  // = (int *)(linkList0_ + curNodeNum * size_links_per_element0_);
            if (layer == 0) {
                data = (int*)get_linklist0(curNodeNum);
            } else {
                data = (int*)get_linklist(curNodeNum, layer);
//                    data = (int *) (linkLists_[curNodeNum] + (layer - 1) * size_links_per_element_);
            }
            size_t size = getListCount((linklistsizeint*)data);
            tableint *datal = (tableint *) (data + 1);


            for (size_t j = 0; j < size; j++) {
                tableint candidate_id = *(datal + j);
//                    if (candidate_id == 0) continue;

                if (visited_array[candidate_id] == visited_array_tag) continue;
                visited_array[candidate_id] = visited_array_tag;
                char *currObj1 = (getDataByInternalId(candidate_id));

                dist_t dist1 = fstdistfunc_(data_point, currObj1, dist_func_param_);
                if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
                    candidateSet.emplace(-dist1, candidate_id);


                    if (!isMarkedDeleted(candidate_id))
                        top_candidates.emplace(dist1, candidate_id);

                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();

                    if (!top_candidates.empty())
                        lowerBound = top_candidates.top().first;
                }
            }
        }
        visited_list_pool_->releaseVisitedList(vl);

        return top_candidates;
    }

    struct ConnectivityRes {
        size_t filter_size;
        size_t largest_size;
        size_t components;
    };

    ConnectivityRes getConnectivity(const std::vector<int>& filtered_ids) {


        std::vector<size_t> com_sizes;

        for(int filter_id : filtered_ids) {
            VisitedList *vl = visited_list_pool_->getFreeVisitedList();
            vl_type *visited_array = vl->mass;
            vl_type visited_array_tag = vl->curV;

            size_t component_size = 0;
            std::queue<int> q;
            q.push(filter_id);
            while(!q.empty()) {
                int u = q.front();
                q.pop();
                component_size ++;

                int *data = (int *) get_linklist0(u);
                size_t size = getListCount((linklistsizeint*)data);

                for(int i = 1;i<=size;i++) {
                    int v = data[i];
                    if(filter_.check(v)) {
                        if(visited_array[v] != visited_array_tag) {
                            visited_array[v] = visited_array_tag;
                            q.push(v);
                        }
                    }else {
                        int *data2 = (int *) get_linklist0(v);
                        size_t size2 = getListCount((linklistsizeint*)data2);
                        for(int j = 1;j<=size2;j++) {
                            int v2 = data2[j];
                            if(filter_.check(v2) && visited_array[v2] != visited_array_tag ) {
                                visited_array[v2] = visited_array_tag;
                                q.push(v2);
                            }
                        }
                    }
                }
            }
            com_sizes.push_back(component_size);
            visited_list_pool_->releaseVisitedList(vl);
        }
        size_t max_size = 0;
        for(size_t s : com_sizes) {
            max_size = std::max(max_size, s);
        }

        return ConnectivityRes{filtered_ids.size(),max_size,com_sizes.size()};
    }

    // bare_bone_search means there is no check for deletions and stop condition is ignored in return of extra performance
    template <bool bare_bone_search = true, bool collect_metrics = false>
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerST(
        tableint ep_id,
        const void *data_point,
        size_t ef,
        BaseFilterFunctor* isIdAllowed = nullptr,
        BaseSearchStopCondition<dist_t>* stop_condition = nullptr) const {
        VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        vl_type *visited_array = vl->mass;
        vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidate_set;

        dist_t lowerBound;
        if (bare_bone_search ||
            (!isMarkedDeleted(ep_id) && filter_.check(ep_id))) {
            char* ep_data = getDataByInternalId(ep_id);
            dist_t dist = fstdistfunc_(data_point, ep_data, dist_func_param_);
            lowerBound = dist;
            top_candidates.emplace(dist, ep_id);
            if (!bare_bone_search && stop_condition) {
                stop_condition->add_point_to_result(getExternalLabel(ep_id), ep_data, dist);
            }
            candidate_set.emplace(-dist, ep_id);
        } else {
            lowerBound = std::numeric_limits<dist_t>::max();
            candidate_set.emplace(-lowerBound, ep_id);
        }

        visited_array[ep_id] = visited_array_tag;

        while (!candidate_set.empty()) {
            std::pair<dist_t, tableint> current_node_pair = candidate_set.top();
            dist_t candidate_dist = -current_node_pair.first;

            bool flag_stop_search;
            if (bare_bone_search) {
                flag_stop_search = candidate_dist > lowerBound;
            } else {
                if (stop_condition) {
                    flag_stop_search = stop_condition->should_stop_search(candidate_dist, lowerBound);
                } else {
                    flag_stop_search = candidate_dist > lowerBound && top_candidates.size() == ef;
                }
            }
            if (flag_stop_search) {
                break;
            }
            candidate_set.pop();

            tableint current_node_id = current_node_pair.second;
            int *data;
            size_t size;
            if (collect_metrics) {
                auto exp_start = std::chrono::high_resolution_clock::now();
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
                auto exp_end = std::chrono::high_resolution_clock::now();
                metric_expansion_time_us += std::chrono::duration_cast<std::chrono::microseconds>(exp_end - exp_start).count();
                metric_hops++;
                metric_expansions++;
                metric_distance_computations += size;
            } else {
                data = (int *) get_linklist0(current_node_id);
                size = getListCount((linklistsizeint*)data);
            }

            for (size_t j = 1; j <= size; j++) {
                int candidate_id = *(data + j);
//                    if (candidate_id == 0) continue;

                if (!(visited_array[candidate_id] == visited_array_tag)) {
                    visited_array[candidate_id] = visited_array_tag;

                    char *currObj1 = (getDataByInternalId(candidate_id));
                    dist_t dist;
                    if (collect_metrics) {
                        auto dist_start = std::chrono::high_resolution_clock::now();
                        dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                        auto dist_end = std::chrono::high_resolution_clock::now();
                        metric_distance_time_us += std::chrono::duration_cast<std::chrono::microseconds>(dist_end - dist_start).count();
                    } else {
                        dist = fstdistfunc_(data_point, currObj1, dist_func_param_);
                    }

                    bool flag_consider_candidate;
                    if (!bare_bone_search && stop_condition) {
                        flag_consider_candidate = stop_condition->should_consider_candidate(dist, lowerBound);
                    } else {
                        flag_consider_candidate = top_candidates.size() < ef || lowerBound > dist;
                    }

                    if (flag_consider_candidate) {
                        candidate_set.emplace(-dist, candidate_id);


                        if (bare_bone_search ||
                            (!isMarkedDeleted(candidate_id) && filter_.check(candidate_id))) {
                            top_candidates.emplace(dist, candidate_id);
                            if (!bare_bone_search && stop_condition) {
                                stop_condition->add_point_to_result(getExternalLabel(candidate_id), currObj1, dist);
                            }
                        }

                        bool flag_remove_extra = false;
                        if (!bare_bone_search && stop_condition) {
                            flag_remove_extra = stop_condition->should_remove_extra();
                        } else {
                            flag_remove_extra = top_candidates.size() > ef;
                        }
                        while (flag_remove_extra) {
                            tableint id = top_candidates.top().second;
                            top_candidates.pop();
                            if (!bare_bone_search && stop_condition) {
                                stop_condition->remove_point_from_result(getExternalLabel(id), getDataByInternalId(id), dist);
                                flag_remove_extra = stop_condition->should_remove_extra();
                            } else {
                                flag_remove_extra = top_candidates.size() > ef;
                            }
                        }

                        if (!top_candidates.empty())
                            lowerBound = top_candidates.top().first;
                    }
                }
            }
        }

        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }


    void getNeighborsByHeuristic2(
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M) {
        if (top_candidates.size() < M) {
            return;
        }

        std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
        std::vector<std::pair<dist_t, tableint>> return_list;
        while (top_candidates.size() > 0) {
            queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
            top_candidates.pop();
        }

        while (queue_closest.size()) {
            if (return_list.size() >= M)
                break;
            std::pair<dist_t, tableint> curent_pair = queue_closest.top();
            dist_t dist_to_query = -curent_pair.first;
            queue_closest.pop();
            bool good = true;
            int cnt = 0;
            for (std::pair<dist_t, tableint> second_pair : return_list) {
                dist_t curdist =
                        fstdistfunc_(getDataByInternalId(second_pair.second),
                                        getDataByInternalId(curent_pair.second),
                                        dist_func_param_);
                dist_t dist2 = -second_pair.first;
                // check
                //if (curdist < dist_to_query&& curdist < dist2) {
                //    good = false;
                //    break;
                //}
                if(curdist < dist_to_query) {
                    cnt ++;
                    if(cnt == 2) {
                        good = false;
                        break;
                    }
                }
				//if (curdist < dist_to_query) {
                //    good = false;
                //    break;
                //}
            }
            if (good) {
                return_list.push_back(curent_pair);
            }
        }

        for (std::pair<dist_t, tableint> curent_pair : return_list) {
            top_candidates.emplace(-curent_pair.first, curent_pair.second);
        }
    }
    void getNeighborsByHeuristic3(
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
    const size_t M) {

    if (top_candidates.size() <= M) {
        return;
    }

    std::vector<std::pair<dist_t, tableint>> candidates;
    while (!top_candidates.empty()) {
        candidates.push_back(top_candidates.top());
        top_candidates.pop();
    }

    std::sort(candidates.begin(), candidates.end(), [](const std::pair<dist_t, tableint>& a, const std::pair<dist_t, tableint>& b) {
        return a.first < b.first;
    });

    size_t efc = candidates.size();
    std::vector<bool> is_selected(efc, false);
    std::vector<int> selected_indices;

    std::vector<std::vector<dist_t>> dist_matrix(efc, std::vector<dist_t>(efc));
    for (size_t i = 0; i < efc; ++i) {
        for (size_t j = i + 1; j < efc; ++j) {
            dist_matrix[i][j] = dist_matrix[j][i] = fstdistfunc_(
                getDataByInternalId(candidates[i].second),
                getDataByInternalId(candidates[j].second),
                dist_func_param_);
        }
    }

    for (size_t i = 0; i < efc; ++i) {
        if (selected_indices.size() >= M) break;

        bool covered = false;
        dist_t dist_to_query = candidates[i].first;

        for (int idx : selected_indices) {
            dist_t curdist = dist_matrix[i][idx];
            if (curdist < dist_to_query) {
                covered = true;
                break;
            }
        }

        if (!covered) {
            is_selected[i] = true;
            selected_indices.push_back(i);
        }
    }

    if (selected_indices.size() < M) {
        std::vector<dist_t> min_dist_to_S(efc, std::numeric_limits<dist_t>::max());
        for (size_t i = 0; i < efc; ++i) {
            for (int idx : selected_indices) {
                min_dist_to_S[i] = std::min(min_dist_to_S[i], dist_matrix[i][idx]);
            }
        }

        while (selected_indices.size() < M) {
            int best_candidate = -1;
            double max_gain = -1.0;

            for (size_t j = 0; j < efc; ++j) {
                if (is_selected[j]) continue;

                double current_gain = 0;
                for (size_t i = 0; i < efc; ++i) {
                    if (!is_selected[i]) {
                        dist_t diff = min_dist_to_S[i] - dist_matrix[j][i];
                        if (diff > 0) current_gain += diff;
                    }
                }

                if (current_gain > max_gain) {
                    max_gain = current_gain;
                    best_candidate = j;
                }
            }

            if (best_candidate == -1) break;

            is_selected[best_candidate] = true;
            selected_indices.push_back(best_candidate);

            for (size_t i = 0; i < efc; ++i) {
                min_dist_to_S[i] = std::min(min_dist_to_S[i], dist_matrix[best_candidate][i]);
            }
        }
    }

    for (int idx : selected_indices) {
        top_candidates.emplace(candidates[idx].first, candidates[idx].second);
    }
}

    linklistsizeint *get_linklist0(tableint internal_id) const {
        return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }


    linklistsizeint *get_linklist0(tableint internal_id, char *data_level0_memory_) const {
        return (linklistsizeint *) (data_level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }


    linklistsizeint *get_linklist(tableint internal_id, int level) const {
        return (linklistsizeint *) (linkLists_[internal_id] + (level - 1) * size_links_per_element_);
    }


    linklistsizeint *get_linklist_at_level(tableint internal_id, int level) const {
        return level == 0 ? get_linklist0(internal_id) : get_linklist(internal_id, level);
    }


    tableint mutuallyConnectNewElement(
        const void *data_point,
        tableint cur_c,
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level,
        bool isUpdate) {
        size_t Mcurmax = level ? maxM_ : 2*M_;
        getNeighborsByHeuristic2(top_candidates, M_);
        if (top_candidates.size() > M_)
            throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

        std::vector<tableint> selectedNeighbors;
        selectedNeighbors.reserve(M_);
        while (top_candidates.size() > 0) {
            selectedNeighbors.push_back(top_candidates.top().second);
            top_candidates.pop();
        }

        tableint next_closest_entry_point = selectedNeighbors.back();

        {
            // lock only during the update
            // because during the addition the lock for cur_c is already acquired
            std::unique_lock <std::mutex> lock(link_list_locks_[cur_c], std::defer_lock);
            if (isUpdate) {
                lock.lock();
            }
            linklistsizeint *ll_cur;
            if (level == 0)
                ll_cur = get_linklist0(cur_c);
            else
                ll_cur = get_linklist(cur_c, level);

            if (*ll_cur && !isUpdate) {
                throw std::runtime_error("The newly inserted element should have blank link list");
            }
            setListCount(ll_cur, selectedNeighbors.size());
            tableint *data = (tableint *) (ll_cur + 1);
            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                if (data[idx] && !isUpdate)
                    throw std::runtime_error("Possible memory corruption");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                data[idx] = selectedNeighbors[idx];
            }
        }

        for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
            std::unique_lock <std::mutex> lock(link_list_locks_[selectedNeighbors[idx]]);

            linklistsizeint *ll_other;
            if (level == 0)
                ll_other = get_linklist0(selectedNeighbors[idx]);
            else
                ll_other = get_linklist(selectedNeighbors[idx], level);

            size_t sz_link_list_other = getListCount(ll_other);

            if (sz_link_list_other > Mcurmax)
                throw std::runtime_error("Bad value of sz_link_list_other");
            if (selectedNeighbors[idx] == cur_c)
                throw std::runtime_error("Trying to connect an element to itself");
            if (level > element_levels_[selectedNeighbors[idx]])
                throw std::runtime_error("Trying to make a link on a non-existent level");

            tableint *data = (tableint *) (ll_other + 1);

            bool is_cur_c_present = false;
            if (isUpdate) {
                for (size_t j = 0; j < sz_link_list_other; j++) {
                    if (data[j] == cur_c) {
                        is_cur_c_present = true;
                        break;
                    }
                }
            }

            // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
            if (!is_cur_c_present) {
                if (sz_link_list_other < Mcurmax) {
                    data[sz_link_list_other] = cur_c;
                    setListCount(ll_other, sz_link_list_other + 1);
                } else {
                    // finding the "weakest" element to replace it with the new one
                    dist_t d_max = fstdistfunc_(getDataByInternalId(cur_c), getDataByInternalId(selectedNeighbors[idx]),
                                                dist_func_param_);
                    // Heuristic:
                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                    candidates.emplace(d_max, cur_c);

                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        candidates.emplace(
                                fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(selectedNeighbors[idx]),
                                                dist_func_param_), data[j]);
                    }

                    getNeighborsByHeuristic2(candidates, Mcurmax);

                    int indx = 0;
                    while (candidates.size() > 0) {
                        data[indx] = candidates.top().second;
                        candidates.pop();
                        indx++;
                    }

                    setListCount(ll_other, indx);
                    // Nearest K:
                    /*int indx = -1;
                    for (int j = 0; j < sz_link_list_other; j++) {
                        dist_t d = fstdistfunc_(getDataByInternalId(data[j]), getDataByInternalId(rez[idx]), dist_func_param_);
                        if (d > d_max) {
                            indx = j;
                            d_max = d;
                        }
                    }
                    if (indx >= 0) {
                        data[indx] = cur_c;
                    } */
                }
            }
        }

        return next_closest_entry_point;
    }


    void resizeIndex(size_t new_max_elements) {
        if (new_max_elements < cur_element_count)
            throw std::runtime_error("Cannot resize, max element is less than the current number of elements");

        visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));

        element_levels_.resize(new_max_elements);

        std::vector<std::mutex>(new_max_elements).swap(link_list_locks_);

        // Reallocate base layer
        char * data_level0_memory_new = (char *) realloc(data_level0_memory_, new_max_elements * size_data_per_element_);
        if (data_level0_memory_new == nullptr)
            throw std::runtime_error("Not enough memory: resizeIndex failed to allocate base layer");
        data_level0_memory_ = data_level0_memory_new;

        // Reallocate all other layers
        char ** linkLists_new = (char **) realloc(linkLists_, sizeof(void *) * new_max_elements);
        if (linkLists_new == nullptr)
            throw std::runtime_error("Not enough memory: resizeIndex failed to allocate other layers");
        linkLists_ = linkLists_new;

        max_elements_ = new_max_elements;
    }

    size_t indexFileSize() const {
        size_t size = 0;
        size += sizeof(offsetLevel0_);
        size += sizeof(max_elements_);
        size += sizeof(cur_element_count);
        size += sizeof(size_data_per_element_);
        size += sizeof(label_offset_);
        size += sizeof(offsetData_);
        size += sizeof(maxlevel_);
        size += sizeof(enterpoint_node_);
        size += sizeof(maxM_);

        size += sizeof(maxM0_);
        size += sizeof(M_);
        size += sizeof(mult_);
        size += sizeof(ef_construction_);

        size += cur_element_count * size_data_per_element_;

        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
            size += sizeof(linkListSize);
            size += linkListSize;
        }
        return size;
    }

    void saveIndex(const std::string &location) {
        std::ofstream output(location, std::ios::binary);
        std::streampos position;

        writeBinaryPOD(output, offsetLevel0_);
        writeBinaryPOD(output, max_elements_);
        writeBinaryPOD(output, cur_element_count);
        writeBinaryPOD(output, size_data_per_element_);
        writeBinaryPOD(output, label_offset_);
        writeBinaryPOD(output, offsetData_);
        writeBinaryPOD(output, maxlevel_);
        writeBinaryPOD(output, enterpoint_node_);
        writeBinaryPOD(output, maxM_);

        writeBinaryPOD(output, maxM0_);
        writeBinaryPOD(output, M_);
        writeBinaryPOD(output, mult_);
        writeBinaryPOD(output, ef_construction_);

        output.write(data_level0_memory_, cur_element_count * size_data_per_element_);

        for (size_t i = 0; i < cur_element_count; i++) {
            unsigned int linkListSize = element_levels_[i] > 0 ? size_links_per_element_ * element_levels_[i] : 0;
            writeBinaryPOD(output, linkListSize);
            if (linkListSize)
                output.write(linkLists_[i], linkListSize);
        }
        output.close();
    }


    void loadIndex(const std::string &location, SpaceInterface<dist_t> *s, size_t max_elements_i = 0) {
        std::ifstream input(location, std::ios::binary);

        if (!input.is_open())
            throw std::runtime_error("Cannot open file");

        clear();
        // get file size:
        input.seekg(0, input.end);
        std::streampos total_filesize = input.tellg();
        input.seekg(0, input.beg);

        readBinaryPOD(input, offsetLevel0_);
        readBinaryPOD(input, max_elements_);
        readBinaryPOD(input, cur_element_count);

        size_t max_elements = max_elements_i;
        if (max_elements < cur_element_count)
            max_elements = max_elements_;
        max_elements_ = max_elements;
        readBinaryPOD(input, size_data_per_element_);
        readBinaryPOD(input, label_offset_);
        readBinaryPOD(input, offsetData_);
        readBinaryPOD(input, maxlevel_);
        readBinaryPOD(input, enterpoint_node_);

        readBinaryPOD(input, maxM_);
        readBinaryPOD(input, maxM0_);
        readBinaryPOD(input, M_);
        readBinaryPOD(input, mult_);
        readBinaryPOD(input, ef_construction_);

        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();

        auto pos = input.tellg();

        input.seekg(cur_element_count * size_data_per_element_, input.cur);
        for (size_t i = 0; i < cur_element_count; i++) {
            if (input.tellg() < 0 || input.tellg() >= total_filesize) {
                throw std::runtime_error("Index seems to be corrupted or unsupported");
            }

            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize != 0) {
                input.seekg(linkListSize, input.cur);
            }
        }

        if (input.tellg() != total_filesize)
            throw std::runtime_error("Index seems to be corrupted or unsupported");

        input.clear();

        input.seekg(pos, input.beg);

        data_level0_memory_ = (char *) malloc(max_elements * size_data_per_element_);
        if (data_level0_memory_ == nullptr)
            throw std::runtime_error("Not enough memory: loadIndex failed to allocate level0");
        input.read(data_level0_memory_, cur_element_count * size_data_per_element_);

        size_links_per_element_ = maxM_ * sizeof(tableint) + sizeof(linklistsizeint);

        size_links_level0_ = maxM0_ * sizeof(tableint) + sizeof(linklistsizeint);
        std::vector<std::mutex>(max_elements).swap(link_list_locks_);
        std::vector<std::mutex>(MAX_LABEL_OPERATION_LOCKS).swap(label_op_locks_);

        visited_list_pool_.reset(new VisitedListPool(1, max_elements));

        linkLists_ = (char **) malloc(sizeof(void *) * max_elements);
        if (linkLists_ == nullptr)
            throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklists");
        element_levels_ = std::vector<int>(max_elements);
        revSize_ = 1.0 / mult_;
        ef_ = 10;
        for (size_t i = 0; i < cur_element_count; i++) {
            label_lookup_[getExternalLabel(i)] = i;
            unsigned int linkListSize;
            readBinaryPOD(input, linkListSize);
            if (linkListSize == 0) {
                element_levels_[i] = 0;
                linkLists_[i] = nullptr;
            } else {
                element_levels_[i] = linkListSize / size_links_per_element_;
                linkLists_[i] = (char *) malloc(linkListSize);
                if (linkLists_[i] == nullptr)
                    throw std::runtime_error("Not enough memory: loadIndex failed to allocate linklist");
                input.read(linkLists_[i], linkListSize);
            }
        }

        for (size_t i = 0; i < cur_element_count; i++) {
            if (isMarkedDeleted(i)) {
                num_deleted_ += 1;
                if (allow_replace_deleted_) deleted_elements.insert(i);
            }
        }

        input.close();

        return;
    }


    template<typename data_t>
    std::vector<data_t> getDataByLabel(labeltype label) const {

        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end() || isMarkedDeleted(search->second)) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        char* data_ptrv = getDataByInternalId(internalId);
        size_t dim = *((size_t *) dist_func_param_);
        std::vector<data_t> data;
        data_t* data_ptr = (data_t*) data_ptrv;
        for (size_t i = 0; i < dim; i++) {
            data.push_back(*data_ptr);
            data_ptr += 1;
        }
        return data;
    }


   
    void markDelete(labeltype label) {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        markDeletedInternal(internalId);
    }


    void markDeletedInternal(tableint internalId) {
        assert(internalId < cur_element_count);
        if (!isMarkedDeleted(internalId)) {
            unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId))+2;
            *ll_cur |= DELETE_MARK;
            num_deleted_ += 1;
            if (allow_replace_deleted_) {
                std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
                deleted_elements.insert(internalId);
            }
        } else {
            throw std::runtime_error("The requested to delete element is already deleted");
        }
    }


    
    void unmarkDelete(labeltype label) {
        // lock all operations with element by label
        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));

        std::unique_lock <std::mutex> lock_table(label_lookup_lock);
        auto search = label_lookup_.find(label);
        if (search == label_lookup_.end()) {
            throw std::runtime_error("Label not found");
        }
        tableint internalId = search->second;
        lock_table.unlock();

        unmarkDeletedInternal(internalId);
    }



    void unmarkDeletedInternal(tableint internalId) {
        assert(internalId < cur_element_count);
        if (isMarkedDeleted(internalId)) {
            unsigned char *ll_cur = ((unsigned char *)get_linklist0(internalId)) + 2;
            *ll_cur &= ~DELETE_MARK;
            num_deleted_ -= 1;
            if (allow_replace_deleted_) {
                std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
                deleted_elements.erase(internalId);
            }
        } else {
            throw std::runtime_error("The requested to undelete element is not deleted");
        }
    }


   
    bool isMarkedDeleted(tableint internalId) const {
        unsigned char *ll_cur = ((unsigned char*)get_linklist0(internalId)) + 2;
        return *ll_cur & DELETE_MARK;
    }


    unsigned short int getListCount(linklistsizeint * ptr) const {
        return *((unsigned short int *)ptr);
    }


    void setListCount(linklistsizeint * ptr, unsigned short int size) const {
        *((unsigned short int*)(ptr))=*((unsigned short int *)&size);
    }


   
    void addPoint(const void *data_point, labeltype label, bool replace_deleted = false) {
        if ((allow_replace_deleted_ == false) && (replace_deleted == true)) {
            throw std::runtime_error("Replacement of deleted elements is disabled in constructor");
        }

        std::unique_lock <std::mutex> lock_label(getLabelOpMutex(label));
        if (!replace_deleted) {
            addPoint(data_point, label, -1);
            return;
        }
        tableint internal_id_replaced;
        std::unique_lock <std::mutex> lock_deleted_elements(deleted_elements_lock);
        bool is_vacant_place = !deleted_elements.empty();
        if (is_vacant_place) {
            internal_id_replaced = *deleted_elements.begin();
            deleted_elements.erase(internal_id_replaced);
        }
        lock_deleted_elements.unlock();

       
        if (!is_vacant_place) {
            addPoint(data_point, label, -1);
        } else {
            
            labeltype label_replaced = getExternalLabel(internal_id_replaced);
            setExternalLabel(internal_id_replaced, label);

            std::unique_lock <std::mutex> lock_table(label_lookup_lock);
            label_lookup_.erase(label_replaced);
            label_lookup_[label] = internal_id_replaced;
            lock_table.unlock();

            unmarkDeletedInternal(internal_id_replaced);
            updatePoint(data_point, internal_id_replaced, 1.0);
        }
    }


    void updatePoint(const void *dataPoint, tableint internalId, float updateNeighborProbability) {
        
        memcpy(getDataByInternalId(internalId), dataPoint, data_size_);

        int maxLevelCopy = maxlevel_;
        tableint entryPointCopy = enterpoint_node_;
       
        if (entryPointCopy == internalId && cur_element_count == 1)
            return;

        int elemLevel = element_levels_[internalId];
        std::uniform_real_distribution<float> distribution(0.0, 1.0);
        for (int layer = 0; layer <= elemLevel; layer++) {
            std::unordered_set<tableint> sCand;
            std::unordered_set<tableint> sNeigh;
            std::vector<tableint> listOneHop = getConnectionsWithLock(internalId, layer);
            if (listOneHop.size() == 0)
                continue;

            sCand.insert(internalId);

            for (auto&& elOneHop : listOneHop) {
                sCand.insert(elOneHop);

                if (distribution(update_probability_generator_) > updateNeighborProbability)
                    continue;

                sNeigh.insert(elOneHop);

                std::vector<tableint> listTwoHop = getConnectionsWithLock(elOneHop, layer);
                for (auto&& elTwoHop : listTwoHop) {
                    sCand.insert(elTwoHop);
                }
            }

            for (auto&& neigh : sNeigh) {
                // if (neigh == internalId)
                //     continue;

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                size_t size = sCand.find(neigh) == sCand.end() ? sCand.size() : sCand.size() - 1;  // sCand guaranteed to have size >= 1
                size_t elementsToKeep = std::min(ef_construction_, size);
                for (auto&& cand : sCand) {
                    if (cand == neigh)
                        continue;

                    dist_t distance = fstdistfunc_(getDataByInternalId(neigh), getDataByInternalId(cand), dist_func_param_);
                    if (candidates.size() < elementsToKeep) {
                        candidates.emplace(distance, cand);
                    } else {
                        if (distance < candidates.top().first) {
                            candidates.pop();
                            candidates.emplace(distance, cand);
                        }
                    }
                }

                getNeighborsByHeuristic2(candidates, layer == 0 ? 2*M_ : maxM_);

                {
                    std::unique_lock <std::mutex> lock(link_list_locks_[neigh]);
                    linklistsizeint *ll_cur;
                    ll_cur = get_linklist_at_level(neigh, layer);
                    size_t candSize = candidates.size();
                    setListCount(ll_cur, candSize);
                    tableint *data = (tableint *) (ll_cur + 1);
                    for (size_t idx = 0; idx < candSize; idx++) {
                        data[idx] = candidates.top().second;
                        candidates.pop();
                    }
                }
            }
        }

        repairConnectionsForUpdate(dataPoint, entryPointCopy, internalId, elemLevel, maxLevelCopy);
    }


    void repairConnectionsForUpdate(
        const void *dataPoint,
        tableint entryPointInternalId,
        tableint dataPointInternalId,
        int dataPointLevel,
        int maxLevel) {
        tableint currObj = entryPointInternalId;
        if (dataPointLevel < maxLevel) {
            dist_t curdist = fstdistfunc_(dataPoint, getDataByInternalId(currObj), dist_func_param_);
            for (int level = maxLevel; level > dataPointLevel; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    unsigned int *data;
                    std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                    data = get_linklist_at_level(currObj, level);
                    int size = getListCount(data);
                    tableint *datal = (tableint *) (data + 1);
#ifdef USE_SSE
                    _mm_prefetch(getDataByInternalId(*datal), _MM_HINT_T0);
#endif
                    for (int i = 0; i < size; i++) {
#ifdef USE_SSE
                        _mm_prefetch(getDataByInternalId(*(datal + i + 1)), _MM_HINT_T0);
#endif
                        tableint cand = datal[i];
                        dist_t d = fstdistfunc_(dataPoint, getDataByInternalId(cand), dist_func_param_);
                        if (d < curdist) {
                            curdist = d;
                            currObj = cand;
                            changed = true;
                        }
                    }
                }
            }
        }

        if (dataPointLevel > maxLevel)
            throw std::runtime_error("Level of item to be updated cannot be bigger than max level");

        for (int level = dataPointLevel; level >= 0; level--) {
            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> topCandidates = searchBaseLayer(
                    currObj, dataPoint, level);

            std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> filteredTopCandidates;
            while (topCandidates.size() > 0) {
                if (topCandidates.top().second != dataPointInternalId)
                    filteredTopCandidates.push(topCandidates.top());

                topCandidates.pop();
            }

            if (filteredTopCandidates.size() > 0) {
                bool epDeleted = isMarkedDeleted(entryPointInternalId);
                if (epDeleted) {
                    filteredTopCandidates.emplace(fstdistfunc_(dataPoint, getDataByInternalId(entryPointInternalId), dist_func_param_), entryPointInternalId);
                    if (filteredTopCandidates.size() > ef_construction_)
                        filteredTopCandidates.pop();
                }

                currObj = mutuallyConnectNewElement(dataPoint, dataPointInternalId, filteredTopCandidates, level, true);
            }
        }
    }


    std::vector<tableint> getConnectionsWithLock(tableint internalId, int level) {
        std::unique_lock <std::mutex> lock(link_list_locks_[internalId]);
        unsigned int *data = get_linklist_at_level(internalId, level);
        int size = getListCount(data);
        std::vector<tableint> result(size);
        tableint *ll = (tableint *) (data + 1);
        memcpy(result.data(), ll, size * sizeof(tableint));
        return result;
    }


    tableint addPoint(const void *data_point, labeltype label, int level) {
        tableint cur_c = 0;
        {

            std::unique_lock <std::mutex> lock_table(label_lookup_lock);
            auto search = label_lookup_.find(label);
            if (search != label_lookup_.end()) {
                tableint existingInternalId = search->second;
                if (allow_replace_deleted_) {
                    if (isMarkedDeleted(existingInternalId)) {
                        throw std::runtime_error("Can't use addPoint to update deleted elements if replacement of deleted elements is enabled.");
                    }
                }
                lock_table.unlock();

                if (isMarkedDeleted(existingInternalId)) {
                    unmarkDeletedInternal(existingInternalId);
                }
                updatePoint(data_point, existingInternalId, 1.0);

                return existingInternalId;
            }

            if (cur_element_count >= max_elements_) {
                throw std::runtime_error("The number of elements exceeds the specified limit");
            }

            cur_c = cur_element_count;
            cur_element_count++;
            label_lookup_[label] = cur_c;
        }

        std::unique_lock <std::mutex> lock_el(link_list_locks_[cur_c]);
        int curlevel = getRandomLevel(mult_);
        if (level > 0)
            curlevel = level;

        element_levels_[cur_c] = curlevel;

        std::unique_lock <std::mutex> templock(global);
        int maxlevelcopy = maxlevel_;
        if (curlevel <= maxlevelcopy)
            templock.unlock();
        tableint currObj = enterpoint_node_;
        tableint enterpoint_copy = enterpoint_node_;

        memset(data_level0_memory_ + cur_c * size_data_per_element_ + offsetLevel0_, 0, size_data_per_element_);

        memcpy(getExternalLabeLp(cur_c), &label, sizeof(labeltype));
        memcpy(getDataByInternalId(cur_c), data_point, data_size_);

        if (curlevel) {
            linkLists_[cur_c] = (char *) malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[cur_c] == nullptr)
                throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
            memset(linkLists_[cur_c], 0, size_links_per_element_ * curlevel + 1);
        }

        if ((signed)currObj != -1) {
            if (curlevel < maxlevelcopy) {
                dist_t curdist = fstdistfunc_(data_point, getDataByInternalId(currObj), dist_func_param_);
                for (int level = maxlevelcopy; level > curlevel; level--) {
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        unsigned int *data;
                        std::unique_lock <std::mutex> lock(link_list_locks_[currObj]);
                        data = get_linklist(currObj, level);
                        int size = getListCount(data);

                        tableint *datal = (tableint *) (data + 1);
                        for (int i = 0; i < size; i++) {
                            tableint cand = datal[i];
                            if (cand < 0 || cand > max_elements_)
                                throw std::runtime_error("cand error");
                            dist_t d = fstdistfunc_(data_point, getDataByInternalId(cand), dist_func_param_);
                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            bool epDeleted = isMarkedDeleted(enterpoint_copy);
            for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                if (level > maxlevelcopy || level < 0)  // possible?
                    throw std::runtime_error("Level error");

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                        currObj, data_point, level);
                if (epDeleted) {
                    top_candidates.emplace(fstdistfunc_(data_point, getDataByInternalId(enterpoint_copy), dist_func_param_), enterpoint_copy);
                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();
                }
                currObj = mutuallyConnectNewElement(data_point, cur_c, top_candidates, level, false);
            }
        } else {
            
            enterpoint_node_ = 0;
            maxlevel_ = curlevel;
        }

        if (curlevel > maxlevelcopy) {
            enterpoint_node_ = cur_c;
            maxlevel_ = curlevel;
        }
        return cur_c;
    }


    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnn(const void *query_data, size_t k, BaseFilterFunctor* isIdAllowed = nullptr) const {
        std::priority_queue<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        tableint currObj = enterpoint_node_;
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_filter;

        for (int level = maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                data = (unsigned int *) get_linklist(currObj, level);
                int size = getListCount(data);
                if(size > M_) {
                    size = M_;
                }
                metric_hops++;
                metric_distance_computations+=size;

                tableint *datal = (tableint *) (data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand < 0 || cand > max_elements_)
                        throw std::runtime_error("cand error");
                    dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }

        std::vector<tableint> ep_ids;
        ep_ids.push_back(currObj);

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;

        top_candidates = searchBaseLayerDirected<false>(
                     ep_ids, query_data, std::max(ef_, k), isIdAllowed);


        while (top_candidates.size() > k) {
            top_candidates.pop();
        }
        while (top_candidates.size() > 0) {
            std::pair<dist_t, tableint> rez = top_candidates.top();
            result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
            top_candidates.pop();
        }
        return result;
    }

    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnn3(const void *query_data, size_t k,int condition,bool add_random,BaseFilterFunctor* isIdAllowed = nullptr) const {
        std::priority_queue<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        tableint currObj = enterpoint_node_;
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_filter;

        for (int level = maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                data = (unsigned int *) get_linklist(currObj, level);
                int size = getListCount(data);
                if(size > M_) {
                    size = M_;
                }
                metric_hops++;
                metric_distance_computations+=size;

                tableint *datal = (tableint *) (data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand < 0 || cand > max_elements_)
                        throw std::runtime_error("cand error");
                    dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }

        std::vector<tableint> ep_ids;
        ep_ids.push_back(currObj);

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;

        if(condition == 0) {
            top_candidates = searchBaseLayerST<false,true>(currObj, query_data, std::max(ef_, k), isIdAllowed);
        }else if(condition == 1) {
            top_candidates = searchBaseLayerOneHop<false,true>(ep_ids, query_data, std::max(ef_, k),add_random,nullptr);
        }else if(condition == 2) {
            top_candidates = searchBaseLayerDirected<false,false>(ep_ids, query_data, std::max(ef_, k),add_random,nullptr);
        }else if(condition == 3) {
            top_candidates = searchBaseLayerTwoHop<false,false>(
                     ep_ids, query_data, std::max(ef_, k),add_random,nullptr);
        }else if(condition == 5) {
            // std::cerr << "ep_ids size: " << ep_ids.size() << std::endl;
            top_candidates = searchBaseLayerMultiDirection<false>(
                     ep_ids, query_data, std::max(ef_, k),add_random,nullptr);
        }else if(condition == 4) {
            top_candidates = searchBaseLayerDirectedABS<false>(ep_ids,query_data,k,ef_/1000,add_random);
        }



        while (top_candidates.size() > k) {
            top_candidates.pop();
        }
        while (top_candidates.size() > 0) {
            std::pair<dist_t, tableint> rez = top_candidates.top();
            result.push(std::pair<dist_t, labeltype>(rez.first, getExternalLabel(rez.second)));
            top_candidates.pop();
        }
        return result;
    }

    std::vector<std::pair<dist_t, labeltype >>
    searchStopConditionClosest(
        const void *query_data,
        BaseSearchStopCondition<dist_t>& stop_condition,
        BaseFilterFunctor* isIdAllowed = nullptr) const {
        std::vector<std::pair<dist_t, labeltype >> result;
        if (cur_element_count == 0) return result;

        tableint currObj = enterpoint_node_;
        dist_t curdist = fstdistfunc_(query_data, getDataByInternalId(enterpoint_node_), dist_func_param_);

        for (int level = maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int *data;

                data = (unsigned int *) get_linklist(currObj, level);
                int size = getListCount(data);
                metric_hops++;
                metric_distance_computations+=size;

                tableint *datal = (tableint *) (data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    if (cand < 0 || cand > max_elements_)
                        throw std::runtime_error("cand error");
                    dist_t d = fstdistfunc_(query_data, getDataByInternalId(cand), dist_func_param_);

                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        top_candidates = searchBaseLayerST<false>(currObj, query_data, 0, isIdAllowed, &stop_condition);

        size_t sz = top_candidates.size();
        result.resize(sz);
        while (!top_candidates.empty()) {
            result[--sz] = top_candidates.top();
            top_candidates.pop();
        }

        stop_condition.filter_results(result);

        return result;
    }


    void checkIntegrity() {
        int connections_checked = 0;
        std::vector <int > inbound_connections_num(cur_element_count, 0);
        for (int i = 0; i < cur_element_count; i++) {
            for (int l = 0; l <= element_levels_[i]; l++) {
                linklistsizeint *ll_cur = get_linklist_at_level(i, l);
                int size = getListCount(ll_cur);
                tableint *data = (tableint *) (ll_cur + 1);
                std::unordered_set<tableint> s;
                for (int j = 0; j < size; j++) {
                    assert(data[j] < cur_element_count);
                    assert(data[j] != i);
                    inbound_connections_num[data[j]]++;
                    s.insert(data[j]);
                    connections_checked++;
                }
                assert(s.size() == size);
            }
        }
        if (cur_element_count > 1) {
            int min1 = inbound_connections_num[0], max1 = inbound_connections_num[0];
            for (int i=0; i < cur_element_count; i++) {
                assert(inbound_connections_num[i] > 0);
                min1 = std::min(inbound_connections_num[i], min1);
                max1 = std::max(inbound_connections_num[i], max1);
            }
            std::cout << "Min inbound: " << min1 << ", Max inbound:" << max1 << "\n";
        }
        std::cout << "integrity ok, checked " << connections_checked << " connections\n";
    }
};
}  // namespace hnswlib

