/**
 * @file Parallel.h
 *
 * A tiny parallel_for built on std::thread. Work items are handed out dynamically (atomic
 * counter), so uneven items (bootstrap replicates that need more MLE iterations) balance well.
 * Results must be written to per-item slots by the callback; the callback must be thread safe
 * with respect to everything except those slots.
 */
#ifndef MSM_PARALLEL_H_
#define MSM_PARALLEL_H_

#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>

namespace msm {

template<typename Func>
void parallel_for(int n_items, int n_threads, Func func) {
	n_threads = std::max(1, std::min(n_threads, n_items));
	if(n_threads == 1) {
		for(int i = 0; i < n_items; i++) {
			func(i);
		}
		return;
	}
	std::atomic<int> next(0);
	auto worker = [&]() {
		for(int i = next.fetch_add(1); i < n_items; i = next.fetch_add(1)) {
			func(i);
		}
	};
	std::vector<std::thread> pool;
	for(int t = 0; t < n_threads; t++) {
		pool.emplace_back(worker);
	}
	for(auto &t : pool) {
		t.join();
	}
}

}

#endif /* MSM_PARALLEL_H_ */
