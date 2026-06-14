#pragma once

#include <vector>
#include <cstdint>
#include <memory>



class PredicateBitmap {
private:

    std::shared_ptr<std::vector<uint8_t>> data_;
    size_t num_elements_;

public:
    PredicateBitmap() : num_elements_(0), data_(std::make_shared<std::vector<uint8_t>>()) {}

    explicit PredicateBitmap(size_t n) : num_elements_(n) {

        data_ = std::make_shared<std::vector<uint8_t>>(n, 0);
    }

    PredicateBitmap(const PredicateBitmap &other) : num_elements_(other.num_elements_) {
        data_ = other.data_;
    }

    PredicateBitmap & operator=(const PredicateBitmap &other) {
        if(this != &other) {
            num_elements_ = other.num_elements_;
            data_ = other.data_;
        }
        return *this;
    }

    void resize(size_t n) {
        num_elements_ = n;

        data_->resize(n, 0);
    }

    inline bool check(uint32_t id) const {
        if (id >= num_elements_) return false;

        return (*data_)[id] != 0;
    }

    inline void set(uint32_t id) {
        if (id < num_elements_) {

            (*data_)[id] = 1;
        }
    }

    inline void unset(uint32_t id) {
        if (id < num_elements_) {
            (*data_)[id] = 0;
        }
    }

    size_t size() const {
        return num_elements_;
    }

    inline void reset() {
        std::fill(data_->begin(), data_->end(), 0);
    }

    inline void setAll() {
        std::fill(data_->begin(), data_->end(), 1);
    }
};

