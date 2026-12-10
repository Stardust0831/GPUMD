/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

// Chengbing Chen: GPU storage and indexing for packed spin projections.
#pragma once
#include "utilities/nep_spin/spin_layout.cuh"
#ifndef __CUDACC_RTC__
#include "utilities/gpu_vector.cuh"
#endif

namespace nep_spin
{
struct ProjectionView {
  const ProjectionRow* rows;
  const ProjectionTerm* terms;
  const float* neighbor_weights;
  const int* paths;

  template <bool CandidateWeights>
  __device__ __forceinline__ ProjectionTerm
  term(ProjectionRow row, int j, int c, int channels, const float* weights) const
  {
    const int index = term_index<CandidateWeights>(row.begin, j, c, channels);
    ProjectionTerm entry = terms[index];
    if (CandidateWeights)
      entry.weight *= weights[paths[index] * channels + c];
    return entry;
  }

  // Paired rows share one adjoint input between the center and neighbor couplings.
  template <bool CandidateWeights, class Consume>
  __device__ __forceinline__ int
  for_each_pair(int m, int c, int channels, const float* weights, Consume consume) const
  {
    auto visit = [&](int index) {
      const ProjectionTerm entry = terms[index];
      float center = entry.weight;
      float neighbor = neighbor_weights[index];
      if (CandidateWeights) {
        center *= weights[paths[2 * index] * channels + c];
        neighbor *= weights[paths[2 * index + 1] * channels + c];
      }
      consume(entry.input, center, neighbor);
    };
    if (rows) {
      const ProjectionRow row = rows[m];
      for (int j = 0; j < row.count; ++j)
        visit(term_index<CandidateWeights>(row.begin, j, c, channels));
      return row.output;
    }
    constexpr int width = SpinProjection::width;
    visit(CandidateWeights ? m : (m / width * channels + c) * width + m % width);
    return m;
  }

private:
  template <bool CandidateWeights>
  __device__ __forceinline__ static int term_index(int begin, int j, int c, int channels)
  {
    return begin + (CandidateWeights ? j : j * channels + c) * SpinProjection::width;
  }
};
#ifndef __CUDACC_RTC__
struct ProjectionStorage {
private:
  GPU_Vector<ProjectionRow> rows_;
  GPU_Vector<ProjectionTerm> terms_;
  GPU_Vector<float> neighbor_weights_;

public:
  GPU_Vector<int> paths;

  void initialize(const Layout& layout, const float* weights, bool transpose, bool paired = false)
  {
    SpinProjection projection(layout, weights, transpose, paired);
    has_pairs_ = paired;
    single_term_rows_ =
      paired &&
      std::all_of(projection.rows.begin(), projection.rows.end(), [](const ProjectionRow& row) {
        return row.count == 1;
      });
    if (!single_term_rows_) {
      rows_.resize(projection.rows.size());
      rows_.copy_from_host(projection.rows.data());
    }
    terms_.resize(projection.packed.size());
    terms_.copy_from_host(projection.packed.data());
    if (!projection.paths.empty()) {
      paths.resize(projection.paths.size());
      paths.copy_from_host(projection.paths.data());
    }
    if (paired) {
      neighbor_weights_.resize(projection.neighbor_weights.size());
      neighbor_weights_.copy_from_host(projection.neighbor_weights.data());
    }
  }

  bool paired() const { return has_pairs_; }

  ProjectionView view() const
  {
    // Equally sized one-term rows stay in their original order and need no index table.
    return {
      single_term_rows_ ? nullptr : rows_.data(),
      terms_.data(),
      has_pairs_ ? neighbor_weights_.data() : nullptr,
      paths.size() ? paths.data() : nullptr};
  }

private:
  bool has_pairs_ = false;
  bool single_term_rows_ = false;
};

struct Storage {
private:
  GPU_Vector<Primitive> primitives_;
  GPU_Vector<Sector> sectors_;
  GPU_Vector<Term> terms_;

public:
  GPU_Vector<int> adjoint_order;
  ProjectionStorage forward, transpose;

private:
  GPU_Vector<Center> centers_;
  GPU_Vector<Harmonic> harmonic_data_;

public:
  View view{};

  void initialize(
    int c,
    int l,
    int s,
    int soc,
    int adjoint_lanes = 1,
    const float* fixed_weights = nullptr,
    bool project_forward = false,
    bool paired = false)
  {
    Layout layout(c, l, s, soc);
    const int elements = (l + 1) * (l + 1) * layout.spin_components;
    if (
      fixed_weights && compact_fused_rows(adjoint_lanes, elements, c > 1) &&
      layout.terms.size() <= size_t(2 * elements))
      paired = false;
    primitives_.resize(layout.primitives.size());
    primitives_.copy_from_host(layout.primitives.data());
    sectors_.resize(layout.sectors.size());
    sectors_.copy_from_host(layout.sectors.data());
    terms_.resize(layout.terms.size());
    terms_.copy_from_host(layout.terms.data());
    if (!paired && adjoint_lanes > 1 && adjoint_lanes != SpinProjection::width) {
      // Offsets followed by term indices. Each geometry row has one writer, in model order.
      std::vector<int> order(adjoint_lanes + 1);
      for (int lane = 0; lane < adjoint_lanes; ++lane) {
        order[lane] = static_cast<int>(order.size());
        for (int t = 0; t < static_cast<int>(layout.terms.size()); ++t)
          if (layout.terms[t].geometry % adjoint_lanes == lane)
            order.push_back(t);
      }
      order[adjoint_lanes] = static_cast<int>(order.size());
      adjoint_order.resize(order.size());
      adjoint_order.copy_from_host(order.data());
    }
    if (project_forward)
      forward.initialize(layout, fixed_weights, false);
    if (paired || adjoint_lanes == SpinProjection::width)
      transpose.initialize(layout, fixed_weights, true, paired);
    centers_.resize(layout.centers.size());
    if (!layout.centers.empty())
      centers_.copy_from_host(layout.centers.data());
    const int count = sizeof(harmonics) / sizeof(harmonics[0]);
    harmonic_data_.resize(count);
    harmonic_data_.copy_from_host(harmonics);
    view = {
      c,
      s,
      l,
      static_cast<int>(layout.primitives.size()),
      layout.spin_components,
      layout.components,
      static_cast<int>(layout.sectors.size()),
      static_cast<int>(layout.terms.size()),
      static_cast<int>(layout.centers.size()),
      layout.path_count,
      layout.local_count,
      layout.dimension,
      primitives_.data(),
      sectors_.data(),
      terms_.data(),
      centers_.data(),
      harmonic_data_.data(),
      count};
  }
};
#endif
} // namespace nep_spin
