#pragma once

#include "hnswalg.h"
#include "reg.h"
#include "predicate_map.h"
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <memory>
#include <cstring>
#include <stdexcept>
#include <queue>
#include <iostream>
#include <fstream>

namespace hnswlib {

template<typename dist_t>
class HubHNSW {
public:
    // 构造函数
    HubHNSW(SpaceInterface<dist_t> *space,
            size_t max_elements,
            float hub_ratio = 0.1,
            size_t max_capacity = 20,
            size_t M = 16,
            size_t ef_construction = 200,
            size_t random_seed = 100,
            dist_t dist_threshold = 0.5)
        : space_(space),
          max_elements_(max_elements),
          hub_ratio_(hub_ratio),
          max_capacity_(max_capacity),
          dist_threshold_(dist_threshold),
          M_(M),
          ef_construction_(ef_construction),
          random_seed_(random_seed),
          dim_(space->get_data_size() / sizeof(float)),
          search_k_(10),
          num_elements_(0) {
		dist_threshold_ = std::numeric_limits<dist_t>::max();
        data_flattened_.resize(max_elements_ * dim_);
        is_hub_mask_.resize(max_elements_, false);
    }

    inline const float* getData(labeltype id) const {
        return data_flattened_.data() + (id * dim_);
    }

    inline float* getData(labeltype id) {
        return data_flattened_.data() + (id * dim_);
    }

    void setSearchK(size_t search_k) { search_k_ = search_k; }
    size_t getSearchK() const { return search_k_; }
    size_t getNumElements() const { return num_elements_; }
    std::vector<labeltype> getHubIds() const { return hub_ids_; }

    // 流式添加单个向量（不触发索引构建）
    void addPointSingle(const float* vector, labeltype id) {
        if (id >= max_elements_) throw std::runtime_error("Exceeded max_elements capacity");
        std::memcpy(getData(id), vector, dim_ * sizeof(float));
        num_elements_ = std::max(num_elements_, id + 1);
    }

    // 批量添加向量（保留原接口）
    void addPoints(const std::vector<std::vector<float>>& vectors) {
        size_t n = vectors.size();
        if (n > max_elements_) throw std::runtime_error("Exceeded max_elements capacity");

        num_elements_ = n;
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(getData(i), vectors[i].data(), dim_ * sizeof(float));
        }

        build();
    }

   
    void build() {
        if (num_elements_ == 0) throw std::runtime_error("No elements added");
        size_t n = num_elements_;

        selectHubs(n);

      
        buildHubIndex();

     
        assignNonHubVectors();

        temp_hnsw_.reset();

        computeHubCentroids();

      
        buildCentroidIndex();
    }


    void releaseTempIndex() {
        temp_hnsw_.reset();
    }
    void saveIndex(const std::string& location) const {
        std::ofstream out(location, std::ios::binary);
       

        // 1. 保存基础参数
        out.write((char*)&max_elements_, sizeof(max_elements_));
        out.write((char*)&hub_ratio_, sizeof(hub_ratio_));
        out.write((char*)&max_capacity_, sizeof(max_capacity_));
        out.write((char*)&dist_threshold_, sizeof(dist_threshold_));
        out.write((char*)&M_, sizeof(M_));
        out.write((char*)&ef_construction_, sizeof(ef_construction_));
        out.write((char*)&random_seed_, sizeof(random_seed_));
        out.write((char*)&dim_, sizeof(dim_));
        out.write((char*)&search_k_, sizeof(search_k_));
        out.write((char*)&num_elements_, sizeof(num_elements_));

        size_t df_size = data_flattened_.size();
        out.write((char*)&df_size, sizeof(df_size));
        if (df_size > 0) out.write((char*)data_flattened_.data(), df_size * sizeof(float));

        size_t hi_size = hub_ids_.size();
        out.write((char*)&hi_size, sizeof(hi_size));
        if (hi_size > 0) out.write((char*)hub_ids_.data(), hi_size * sizeof(labeltype));

        size_t ii_size = inverted_index_.size();
        out.write((char*)&ii_size, sizeof(ii_size));
        if (ii_size > 0) out.write((char*)inverted_index_.data(), ii_size * sizeof(labeltype));

        size_t c_size = centroids_.size();
        out.write((char*)&c_size, sizeof(c_size));
        for (size_t i = 0; i < c_size; ++i) {
            out.write((char*)centroids_[i].data(), dim_ * sizeof(float));
        }

        size_t var_size = variances_.size();
        out.write((char*)&var_size, sizeof(var_size));
        if (var_size > 0) out.write((char*)variances_.data(), var_size * sizeof(float));

        out.close();

        if (hub_navix_) {
            hub_navix_->saveIndex(location + ".navix");
        }
    }


    void loadIndex(const std::string& location) {
        std::ifstream in(location, std::ios::binary);
        if (!in.is_open()) {
            throw std::runtime_error("Failed to open file for reading: " + location);
        }

        in.read((char*)&max_elements_, sizeof(max_elements_));
        in.read((char*)&hub_ratio_, sizeof(hub_ratio_));
        in.read((char*)&max_capacity_, sizeof(max_capacity_));
        in.read((char*)&dist_threshold_, sizeof(dist_threshold_));
        in.read((char*)&M_, sizeof(M_));
        in.read((char*)&ef_construction_, sizeof(ef_construction_));
        in.read((char*)&random_seed_, sizeof(random_seed_));
        in.read((char*)&dim_, sizeof(dim_));
        in.read((char*)&search_k_, sizeof(search_k_));
        in.read((char*)&num_elements_, sizeof(num_elements_));


        size_t df_size = 0;
        in.read((char*)&df_size, sizeof(df_size));
        data_flattened_.resize(df_size);
        if (df_size > 0) in.read((char*)data_flattened_.data(), df_size * sizeof(float));

    
        size_t hi_size = 0;
        in.read((char*)&hi_size, sizeof(hi_size));
        hub_ids_.resize(hi_size);
        if (hi_size > 0) in.read((char*)hub_ids_.data(), hi_size * sizeof(labeltype));

        is_hub_mask_.assign(max_elements_, false);
        for (labeltype hub_id : hub_ids_) {
            is_hub_mask_[hub_id] = true;
        }

        size_t ii_size = 0;
        in.read((char*)&ii_size, sizeof(ii_size));
        inverted_index_.resize(ii_size);
        if (ii_size > 0) in.read((char*)inverted_index_.data(), ii_size * sizeof(labeltype));

        size_t c_size = 0;
        in.read((char*)&c_size, sizeof(c_size));
        centroids_.resize(c_size, std::vector<float>(dim_));
        for (size_t i = 0; i < c_size; ++i) {
            in.read((char*)centroids_[i].data(), dim_ * sizeof(float));
        }

        size_t var_size = 0;
        in.read((char*)&var_size, sizeof(var_size));
        variances_.resize(var_size);
        if (var_size > 0) in.read((char*)variances_.data(), var_size * sizeof(float));

        in.close();

      
        hub_navix_ = std::make_unique<Navix<dist_t>>(space_, location + ".navix");


        temp_hnsw_.reset();
    }


    PredicateBitmap generateHubFilter(const PredicateBitmap& all_filter) const {
        PredicateBitmap hub_filter(hub_ids_.size());
        for (size_t i = 0; i < hub_ids_.size(); i++) {
            if (hasValidVector(i, all_filter)) hub_filter.set(i);
        }
        return hub_filter;
    }

    std::priority_queue<std::pair<dist_t, labeltype>>
    searchKnnWithHubFilter(const float* query, size_t k,
                           const PredicateBitmap& all_filter,
                           const PredicateBitmap& hub_filter) {
        hub_navix_->filter_ = hub_filter;
        auto hub_results = hub_navix_->searchKnn(query, search_k_);
        std::priority_queue<std::pair<dist_t, labeltype>> results;

        while (!hub_results.empty()) {
            size_t hub_idx = hub_results.top().second;
            hub_results.pop();
            size_t start_pos = hub_idx * (1 + max_capacity_);
            size_t count = inverted_index_[start_pos];
            for (size_t i = 1; i <= count; i++) {
                labeltype vec_id = inverted_index_[start_pos + i];
                if (all_filter.check(vec_id)) {
                    dist_t dist = space_->get_dist_func()(query, getData(vec_id), space_->get_dist_func_param());
                    results.push({dist, vec_id});
                    if (results.size() > k) results.pop();
                }
            }
        }
        return results;
    }

    std::priority_queue<std::pair<dist_t, labeltype>>
    searchKnn(const float* query, size_t k, const PredicateBitmap& all_filter) {
        auto hub_filter = generateHubFilter(all_filter);
        return searchKnnWithHubFilter(query, k, all_filter, hub_filter);
    }

    std::priority_queue<std::pair<dist_t, labeltype>>
    searchHubs(const float* query, size_t k) {
        return hub_navix_->searchKnn(query, k);
    }

    Navix<dist_t>* getHubNavix() const {
        return hub_navix_.get();
    }

private:
    SpaceInterface<dist_t> *space_;
    size_t max_elements_;
    float hub_ratio_;
    size_t max_capacity_;
    dist_t dist_threshold_;
    size_t M_;
    size_t ef_construction_;
    size_t random_seed_;
    size_t dim_;
    size_t search_k_;
    size_t num_elements_;

    std::vector<float> data_flattened_;
    std::vector<bool> is_hub_mask_;
    std::vector<labeltype> hub_ids_;
    std::vector<labeltype> inverted_index_;
    std::vector<std::vector<float>> centroids_;
    std::vector<float> variances_;

    std::unique_ptr<HierarchicalNSW<dist_t>> temp_hnsw_;
    std::unique_ptr<Navix<dist_t>> hub_navix_;

    void selectHubs(size_t n) {
        size_t num_hubs = static_cast<size_t>(n * hub_ratio_);
        if (num_hubs == 0) num_hubs = 1;
        std::vector<labeltype> all_ids(n);
        for (size_t i = 0; i < n; i++) all_ids[i] = i;
        std::mt19937 rng(random_seed_);
        std::shuffle(all_ids.begin(), all_ids.end(), rng);
        hub_ids_.clear();
        std::fill(is_hub_mask_.begin(), is_hub_mask_.end(), false);
        for (size_t i = 0; i < num_hubs; i++) {
            hub_ids_.push_back(all_ids[i]);
            is_hub_mask_[all_ids[i]] = true;
        }
        std::sort(hub_ids_.begin(), hub_ids_.end());
    }

    void buildHubIndex() {
        size_t hub_capacity = std::max((size_t)100000, hub_ids_.size() * 2);
        temp_hnsw_ = std::make_unique<HierarchicalNSW<dist_t>>(space_, hub_capacity, M_, ef_construction_, random_seed_);
        // 设置较高的 ef 以确保点分配时的搜索精度
        temp_hnsw_->setEf(std::max((size_t)50, ef_construction_));

        inverted_index_.assign(hub_ids_.size() * (1 + max_capacity_), 0);
        for (size_t i = 0; i < hub_ids_.size(); i++) {
            temp_hnsw_->addPoint(getData(hub_ids_[i]), i);
            size_t start_pos = i * (1 + max_capacity_);
            inverted_index_[start_pos] = 1;
            inverted_index_[start_pos + 1] = hub_ids_[i];
        }
    }
	
    void assignNonHubVectors() {
        for (size_t i = 0; i < num_elements_; i++) {

            if(i % 10000 == 0){
              std::cout << "assign " << i << " | temp_hnsw count: " << temp_hnsw_->cur_element_count << "\n" << std::flush;
            }
            if (is_hub_mask_[i]) continue;

            auto hub_results = temp_hnsw_->searchKnn(getData(i), 1);

            // 1: 最近的也在阈值外
            if (hub_results.empty() || hub_results.top().first > dist_threshold_) {
                createNewHubWithRebalance(i);
            }
            else {
                size_t nearest_h_idx = hub_results.top().second;
                dist_t dist_to_nearest = hub_results.top().first;
                size_t start_pos = nearest_h_idx * (1 + max_capacity_);
                size_t& count = inverted_index_[start_pos];

                // 2: 在阈值内且 Hub 没满
                if (count < max_capacity_) {
                    inverted_index_[start_pos + count + 1] = i;
                    count++;
                }
                // 3: 在阈值内但最近的已满，重平衡
                else {
                    labeltype nearest_hub_vec_id = hub_ids_[nearest_h_idx];
                    dist_t max_d_in_hub = -1.0;
                    size_t furthest_pos = 0;

                    // 寻找当前 Hub 里离 Hub 向量最远的点
                    for (size_t j = 2; j <= count; j++) {
                        labeltype member_id = inverted_index_[start_pos + j];
                        dist_t d = space_->get_dist_func()(getData(member_id), getData(nearest_hub_vec_id), space_->get_dist_func_param());
                        if (d > max_d_in_hub) {
                            max_d_in_hub = d;
                            furthest_pos = j;
                        }
                    }

                    // 如果当前点比 Hub 内最远的点还要远，当前点不够格进入，自己成为新 Hub
                    if (dist_to_nearest >= max_d_in_hub) {
                        createNewHubWithRebalance(i);
                    }
                    // 否则，当前点挤掉最远点，最远点去成为新 Hub
                    else {
                        labeltype displaced_node_id = inverted_index_[start_pos + furthest_pos];
                        inverted_index_[start_pos + furthest_pos] = i; // 顶替
                        createNewHubWithRebalance(displaced_node_id);
                    }
                }
            }
        }
    }
	
	/*
	void assignNonHubVectors(size_t k_assignment = 1) {
        for (size_t i = 0; i < num_elements_; i++) {
            if (i % 10000 == 0) {
                std::cout << "assign " << i << " | hubs: " << hub_ids_.size() 
                          << " | temp_hnsw: " << temp_hnsw_->cur_element_count << "\n" << std::flush;
            }
            if (is_hub_mask_[i]) continue;

            // 1. 搜索最近的 k_assignment 个 Hub
            // HNSW 的 searchKnn 返回的是大顶堆（最远的在 top）
            auto hub_results_heap = temp_hnsw_->searchKnn(getData(i), k_assignment);
            
            // 将堆转换为有序向量（从近到远）
            std::vector<std::pair<dist_t, size_t>> candidates;
            while (!hub_results_heap.empty()) {
                candidates.push_back(hub_results_heap.top());
                hub_results_heap.pop();
            }
            // 因为是从大顶堆出来的，反转后 [0] 是最近的
            std::reverse(candidates.begin(), candidates.end());

            bool assigned = false;

            // 2. 遍历候选者，寻找第一个有空位的 Hub
            for (auto& cand : candidates) {
                dist_t dist_to_cand = cand.first;
                size_t cand_h_idx = cand.second;

                // 如果最近的 Hub 都超过了阈值，后面的更远，直接跳出检查
                if (dist_to_cand > dist_threshold_){
					std::cout << "too far..." << std::endl;
				}

                size_t start_pos = cand_h_idx * (1 + max_capacity_);
                size_t& count = inverted_index_[start_pos];

                // 场景 2: 在阈值内且该候选 Hub 没满
                if (count < max_capacity_) {
                    inverted_index_[start_pos + count + 1] = i;
                    count++;
                    assigned = true;
                    break; // 分配成功，处理下一个点
                }
            }

            // 3. 如果前 K 个全部不满足条件（全满或全太远），执行原有的场景 1 或场景 3
            if (!assigned) {
                // 如果搜索结果为空
                if (candidates.empty()) {
					std::cout << "empty candidates" << std::endl;
                    createNewHubWithRebalance(i);
                }
                else {
                    // 取回最匹配（距离最近）的那个 Hub 
                    // 即使它满了，也要基于它做置换竞争（Scenario 3）
                    dist_t dist_to_nearest = candidates[0].first;
                    size_t nearest_h_idx = candidates[0].second;

                    // 场景 1 兼容逻辑: 最近的也在阈值外
                    if (dist_to_nearest > dist_threshold_) {
						std::cout << "too far from nearest" << std::endl;
                        createNewHubWithRebalance(i);
                    }
                    // 场景 3 兼容逻辑: 就在最近的这个已满的 Hub 里进行置换竞争
                    else {
                        size_t start_pos = nearest_h_idx * (1 + max_capacity_);
                        size_t& count = inverted_index_[start_pos];
                        
                        labeltype nearest_hub_vec_id = hub_ids_[nearest_h_idx];
                        dist_t max_d_in_hub = -1.0;
                        size_t furthest_pos = 0;

                        // 寻找当前 Hub 里离其核心向量最远的点
                        for (size_t j = 2; j <= count; j++) {
                            labeltype member_id = inverted_index_[start_pos + j];
                            dist_t d = space_->get_dist_func()(getData(member_id), getData(nearest_hub_vec_id), space_->get_dist_func_param());
                            if (d > max_d_in_hub) {
                                max_d_in_hub = d;
                                furthest_pos = j;
                            }
                        }

                        if (dist_to_nearest >= max_d_in_hub) {
							std::cout << "rebalance self" << std::endl;
                            createNewHubWithRebalance(i);
                        }
                        else {
                            labeltype displaced_node_id = inverted_index_[start_pos + furthest_pos];
                            inverted_index_[start_pos + furthest_pos] = i; 
							std::cout << "rebalance other" << std::endl;
                            createNewHubWithRebalance(displaced_node_id);
                        }
                    }
                }
            }
        }
    }
	*/
    void createNewHubWithRebalance(labeltype vec_id) {
        size_t new_hub_idx = hub_ids_.size();
        hub_ids_.push_back(vec_id);
        is_hub_mask_[vec_id] = true;

        temp_hnsw_->addPoint(getData(vec_id), new_hub_idx);

        size_t start_pos = new_hub_idx * (1 + max_capacity_);
        if (inverted_index_.size() <= start_pos) {
            inverted_index_.resize(start_pos + (1 + max_capacity_), 0);
        }
        inverted_index_[start_pos] = 1;
        inverted_index_[start_pos + 1] = vec_id;

        // 抢夺邻域内其他 Hub 的点
        rebalanceNearbyPoints(new_hub_idx);
    }

    void rebalanceNearbyPoints(size_t new_hub_idx) {
        labeltype new_hub_vec_id = hub_ids_[new_hub_idx];
        const float* new_hub_vec = getData(new_hub_vec_id);
        size_t new_start_pos = new_hub_idx * (1 + max_capacity_);
        size_t& new_count = inverted_index_[new_start_pos];

        // 在邻域内搜寻 Top-10 的 Hubs
        auto nearby_hubs = temp_hnsw_->searchKnn(new_hub_vec, 10);

        while (!nearby_hubs.empty()) {
            size_t old_hub_idx = nearby_hubs.top().second;
            nearby_hubs.pop();

            if (old_hub_idx == new_hub_idx) continue;

            size_t old_start_pos = old_hub_idx * (1 + max_capacity_);
            size_t& old_count = inverted_index_[old_start_pos];
            labeltype old_hub_vec_id = hub_ids_[old_hub_idx];

            for (size_t j = 2; j <= old_count; j++) {
                if (new_count >= max_capacity_) return; // 抢满了

                labeltype entry_id = inverted_index_[old_start_pos + j];
                dist_t d_to_old = space_->get_dist_func()(getData(entry_id), getData(old_hub_vec_id), space_->get_dist_func_param());
                dist_t d_to_new = space_->get_dist_func()(getData(entry_id), new_hub_vec, space_->get_dist_func_param());

                // 如果离新中心更近，且满足新中心的阈值限制
                if (d_to_new < d_to_old && d_to_new <= dist_threshold_) {
                    inverted_index_[new_start_pos + new_count + 1] = entry_id;
                    new_count++;

                    // 从旧 Hub 内去除
                    if (j < old_count) {
                        inverted_index_[old_start_pos + j] = inverted_index_[old_start_pos + old_count];
                    }
                    old_count--;
                    j--;
                    if (new_count >= max_capacity_) return;
                }
            }
        }
    }

    void computeHubCentroids() {
        size_t current_hubs = hub_ids_.size();
        centroids_.assign(current_hubs, std::vector<float>(dim_, 0.0f));
        variances_.assign(current_hubs, 0.0f);
        for (size_t i = 0; i < current_hubs; i++) {
            size_t start_pos = i * (1 + max_capacity_);
            size_t count = inverted_index_[start_pos];
            if (count == 0) continue;
            for (size_t j = 1; j <= count; j++) {
                const float* vec_data = getData(inverted_index_[start_pos + j]);
                for (size_t d = 0; d < dim_; d++) centroids_[i][d] += vec_data[d];
            }
            for (size_t d = 0; d < dim_; d++) centroids_[i][d] /= count;
            float variance = 0.0f;
            for (size_t j = 1; j <= count; j++) {
                variance += space_->get_dist_func()(centroids_[i].data(), getData(inverted_index_[start_pos + j]), space_->get_dist_func_param());
            }
            variances_[i] = variance / count;
        }
    }

    void buildCentroidIndex() {
        hub_navix_ = std::make_unique<Navix<dist_t>>(space_, hub_ids_.size(), M_, ef_construction_, random_seed_);
        for (size_t i = 0; i < centroids_.size(); i++) hub_navix_->addPoint(centroids_[i].data(), i);
    }

    bool hasValidVector(size_t hub_idx, const PredicateBitmap& filter) const {
        size_t start_pos = hub_idx * (1 + max_capacity_);
        size_t count = inverted_index_[start_pos];
        for (size_t i = 1; i <= count; i++) if (filter.check(inverted_index_[start_pos + i])) return true;
        return false;
    }
};

}