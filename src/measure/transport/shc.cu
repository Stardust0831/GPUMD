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

/*----------------------------------------------------------------------------80
Spectral heat current (SHC) calculations. Reference:
[1] Z. Fan, H. Dong, A. Harju, T. Ala-Nissila, Homogeneous nonequilibrium
molecular dynamics method for heat transport and spectral decomposition
with many-body potentials, Phys. Rev. B 99, 064308 (2019).

Major contributors:
  Zheyong Fan: Initial implementation.
  Alexander J. Gabourie: Corrected SHC accumulation across successive runs.
  Ke Xu: SHC calculations for multiple groups in one run.
  Ting Liang: Extended multi-group SHC to arbitrary grouping methods.
------------------------------------------------------------------------------*/

#include "measure/parse_utilities.cuh"
#include "model/group.cuh"
#include "shc.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"

const int BLOCK_SIZE_SHC = 128;

void SHC::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (!compute_) {
    return;
  }

  if (Nc_ > number_of_steps / sample_interval_) {
    PRINT_INPUT_ERROR(
      "The number of SHC correlation steps should not exceed the number of sampled frames.\n");
  }

  num_time_origins_ = 0;
  if (-1 == group_method_) {
    group_size_ = atom.number_of_atoms;
    group_num_ = 1;
  } else {
    if (group_id_ == -1) {
      group_size_ = atom.number_of_atoms;
      group_num_ = group[group_method_].number;
    } else {
      group_size_ = group[group_method_].cpu_size[group_id_];
      group_num_ = 1;
    }
  }

  vx_.resize(static_cast<size_t>(group_size_) * Nc_);
  vy_.resize(static_cast<size_t>(group_size_) * Nc_);
  vz_.resize(static_cast<size_t>(group_size_) * Nc_);
  sx_.resize(static_cast<size_t>(group_size_) * Nc_);
  sy_.resize(static_cast<size_t>(group_size_) * Nc_);
  sz_.resize(static_cast<size_t>(group_size_) * Nc_);
  ki_negative_.resize(Nc_ * group_num_, 0.0);
  ko_negative_.resize(Nc_ * group_num_, 0.0);
  ki_positive_.resize(Nc_ * group_num_, 0.0);
  ko_positive_.resize(Nc_ * group_num_, 0.0);
  ki_.resize((Nc_ * 2 - 1) * group_num_);
  ko_.resize((Nc_ * 2 - 1) * group_num_);
  ki_.assign((Nc_ * 2 - 1) * group_num_, 0.0);
  ko_.assign((Nc_ * 2 - 1) * group_num_, 0.0);
  shc_i_.resize(num_omega_ * group_num_);
  shc_o_.resize(num_omega_ * group_num_);
  shc_i_.assign(num_omega_ * group_num_, 0.0);
  shc_o_.assign(num_omega_ * group_num_, 0.0);
}

static __global__ void gpu_find_k(
  const int group_size,
  const int correlation_step,
  const double* g_sx,
  const double* g_sy,
  const double* g_sz,
  const double* g_vx,
  const double* g_vy,
  const double* g_vz,
  double* g_ki,
  double* g_ko)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  const size_t size_sum = static_cast<size_t>(bid) * group_size;
  int number_of_rounds = (group_size - 1) / BLOCK_SIZE_SHC + 1;
  __shared__ double s_ki[BLOCK_SIZE_SHC];
  __shared__ double s_ko[BLOCK_SIZE_SHC];
  double ki = 0.0;
  double ko = 0.0;

  for (int round = 0; round < number_of_rounds; ++round) {
    int n = tid + round * BLOCK_SIZE_SHC;
    if (n < group_size) {
      ki += g_sx[n] * g_vx[size_sum + n] + g_sy[n] * g_vy[size_sum + n];
      ko += g_sz[n] * g_vz[size_sum + n];
    }
  }
  s_ki[tid] = ki;
  s_ko[tid] = ko;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_ki[tid] += s_ki[tid + offset];
      s_ko[tid] += s_ko[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    if (bid <= correlation_step) {
      g_ki[correlation_step - bid] += s_ki[0];
      g_ko[correlation_step - bid] += s_ko[0];
    } else {
      g_ki[correlation_step + gridDim.x - bid] += s_ki[0];
      g_ko[correlation_step + gridDim.x - bid] += s_ko[0];
    }
  }
}

static __global__ void gpu_copy_data(
  const int group_size,
  const int offset,
  const int* g_group_contents,
  double* g_sx_o,
  double* g_sy_o,
  double* g_sz_o,
  double* g_vx_o,
  double* g_vy_o,
  double* g_vz_o,
  const double* g_sx_i,
  const double* g_sy_i,
  const double* g_sz_i,
  const double* g_vx_i,
  const double* g_vy_i,
  const double* g_vz_i)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;

  if (n < group_size) {
    int m = g_group_contents[offset + n];
    g_sx_o[n] = g_sx_i[m];
    g_sy_o[n] = g_sy_i[m];
    g_sz_o[n] = g_sz_i[m];
    g_vx_o[n] = g_vx_i[m];
    g_vy_o[n] = g_vy_i[m];
    g_vz_o[n] = g_vz_i[m];
  }
}

void SHC::end_of_step(
  const int number_of_steps,
  const int step,
  const double global_time,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  GPU_Vector<double>& thermo,
  Force& force)
{
  if (!compute_) {
    return;
  }
  if ((step + 1) % sample_interval_ != 0) {
    return;
  }
  int sample_step = step / sample_interval_; // 0, 1, ..., Nc-1, Nc, Nc+1, ...
  int correlation_step = sample_step % Nc_;  // 0, 1, ..., Nc-1, 0, 1, ...
  const size_t offset = static_cast<size_t>(correlation_step) * group_size_;

  const int N = atom.number_of_atoms;

  const int tensor[3][3] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
  const double* sx_tmp = atom.virial_per_atom.data() + N * tensor[direction_][0];
  const double* sy_tmp = atom.virial_per_atom.data() + N * tensor[direction_][1];
  const double* sz_tmp = atom.virial_per_atom.data() + N * tensor[direction_][2];
  const double* vx_tmp = atom.velocity_per_atom.data();
  const double* vy_tmp = atom.velocity_per_atom.data() + N;
  const double* vz_tmp = atom.velocity_per_atom.data() + N * 2;

  if (-1 == group_method_) {
    CHECK(gpuMemcpy(sx_.data() + offset, sx_tmp, sizeof(double) * N, gpuMemcpyDeviceToDevice));
    CHECK(gpuMemcpy(sy_.data() + offset, sy_tmp, sizeof(double) * N, gpuMemcpyDeviceToDevice));
    CHECK(gpuMemcpy(sz_.data() + offset, sz_tmp, sizeof(double) * N, gpuMemcpyDeviceToDevice));
    CHECK(gpuMemcpy(vx_.data() + offset, vx_tmp, sizeof(double) * N, gpuMemcpyDeviceToDevice));
    CHECK(gpuMemcpy(vy_.data() + offset, vy_tmp, sizeof(double) * N, gpuMemcpyDeviceToDevice));
    CHECK(gpuMemcpy(vz_.data() + offset, vz_tmp, sizeof(double) * N, gpuMemcpyDeviceToDevice));
  } else {
    if (group_id_ == -1) {
      for (int n = 1; n < group_num_; ++n) {
        const size_t offset_s =
          static_cast<size_t>(Nc_) * group[group_method_].cpu_size_sum[n] +
          static_cast<size_t>(correlation_step) * group[group_method_].cpu_size[n];
        gpu_copy_data<<<
          (group[group_method_].cpu_size[n] - 1) / BLOCK_SIZE_SHC + 1,
          BLOCK_SIZE_SHC>>>(
          group[group_method_].cpu_size[n],
          group[group_method_].cpu_size_sum[n],
          group[group_method_].contents.data(),
          sx_.data() + offset_s,
          sy_.data() + offset_s,
          sz_.data() + offset_s,
          vx_.data() + offset_s,
          vy_.data() + offset_s,
          vz_.data() + offset_s,
          sx_tmp,
          sy_tmp,
          sz_tmp,
          vx_tmp,
          vy_tmp,
          vz_tmp);
        GPU_CHECK_KERNEL
      }
    } else {
      gpu_copy_data<<<(group_size_ - 1) / BLOCK_SIZE_SHC + 1, BLOCK_SIZE_SHC>>>(
        group_size_,
        group[group_method_].cpu_size_sum[group_id_],
        group[group_method_].contents.data(),
        sx_.data() + offset,
        sy_.data() + offset,
        sz_.data() + offset,
        vx_.data() + offset,
        vy_.data() + offset,
        vz_.data() + offset,
        sx_tmp,
        sy_tmp,
        sz_tmp,
        vx_tmp,
        vy_tmp,
        vz_tmp);
    }
    GPU_CHECK_KERNEL
  }

  if (sample_step >= Nc_ - 1) {
    ++num_time_origins_;

    if (group_id_ == -1) {
      for (int n = 1; n < group_num_; ++n) {
        const size_t offset_s = static_cast<size_t>(Nc_) * group[group_method_].cpu_size_sum[n];
        const size_t offset_e =
          offset_s + static_cast<size_t>(correlation_step) * group[group_method_].cpu_size[n];
        gpu_find_k<<<Nc_, BLOCK_SIZE_SHC>>>(
          group[group_method_].cpu_size[n],
          correlation_step,
          sx_.data() + offset_e,
          sy_.data() + offset_e,
          sz_.data() + offset_e,
          vx_.data() + offset_s,
          vy_.data() + offset_s,
          vz_.data() + offset_s,
          ki_negative_.data() + Nc_ * n,
          ko_negative_.data() + Nc_ * n);
        GPU_CHECK_KERNEL

        gpu_find_k<<<Nc_, BLOCK_SIZE_SHC>>>(
          group[group_method_].cpu_size[n],
          correlation_step,
          vx_.data() + offset_e,
          vy_.data() + offset_e,
          vz_.data() + offset_e,
          sx_.data() + offset_s,
          sy_.data() + offset_s,
          sz_.data() + offset_s,
          ki_positive_.data() + Nc_ * n,
          ko_positive_.data() + Nc_ * n);
        GPU_CHECK_KERNEL
      }
    } else {
      gpu_find_k<<<Nc_, BLOCK_SIZE_SHC>>>(
        group_size_,
        correlation_step,
        sx_.data() + offset,
        sy_.data() + offset,
        sz_.data() + offset,
        vx_.data(),
        vy_.data(),
        vz_.data(),
        ki_negative_.data(),
        ko_negative_.data());
      GPU_CHECK_KERNEL

      gpu_find_k<<<Nc_, BLOCK_SIZE_SHC>>>(
        group_size_,
        correlation_step,
        vx_.data() + offset,
        vy_.data() + offset,
        vz_.data() + offset,
        sx_.data(),
        sy_.data(),
        sz_.data(),
        ki_positive_.data(),
        ko_positive_.data());
      GPU_CHECK_KERNEL
    }
  }
}

void SHC::average_k()
{
  std::vector<double> ki_negative_cpu(Nc_ * group_num_);
  std::vector<double> ko_negative_cpu(Nc_ * group_num_);
  std::vector<double> ki_positive_cpu(Nc_ * group_num_);
  std::vector<double> ko_positive_cpu(Nc_ * group_num_);
  ki_negative_.copy_to_host(ki_negative_cpu.data());
  ko_negative_.copy_to_host(ko_negative_cpu.data());
  ki_positive_.copy_to_host(ki_positive_cpu.data());
  ko_positive_.copy_to_host(ko_positive_cpu.data());

  const double scalar = 1000.0 / TIME_UNIT_CONVERSION / num_time_origins_;
  if (group_id_ == -1) {
    for (int n = 1; n < group_num_; ++n) {
      const int offset_k = (Nc_ * 2 - 1) * n;
      const int offset_n = Nc_ * n;
      for (int nc = 0; nc < Nc_ - 1; ++nc) {
        ki_[nc + offset_k] = ki_negative_cpu[Nc_ - nc - 1 + offset_n] * scalar;
        ko_[nc + offset_k] = ko_negative_cpu[Nc_ - nc - 1 + offset_n] * scalar;
      }
      for (int nc = 0; nc < Nc_; ++nc) {
        ki_[nc + Nc_ - 1 + offset_k] = ki_positive_cpu[nc + offset_n] * scalar;
        ko_[nc + Nc_ - 1 + offset_k] = ko_positive_cpu[nc + offset_n] * scalar;
      }
    }
  } else {
    for (int nc = 0; nc < Nc_ - 1; ++nc) {
      ki_[nc] = ki_negative_cpu[Nc_ - nc - 1] * scalar;
      ko_[nc] = ko_negative_cpu[Nc_ - nc - 1] * scalar;
    }

    for (int nc = 0; nc < Nc_; ++nc) {
      ki_[nc + Nc_ - 1] = ki_positive_cpu[nc] * scalar;
      ko_[nc + Nc_ - 1] = ko_positive_cpu[nc] * scalar;
    }
  }
}

void SHC::find_shc(const double dt_in_ps, const double d_omega)
{
  if (group_id_ == -1) {
    for (int n = 1; n < group_num_; ++n) {
      const int offset_k = (Nc_ * 2 - 1) * n;
      for (int nc = 0; nc < Nc_ * 2 - 1; ++nc) {
        const double hann_window = (cos(PI * (nc + 1 - Nc_) / Nc_) + 1.0) * 0.5;
        ki_[nc + offset_k] *= hann_window;
        ko_[nc + offset_k] *= hann_window;
      }
    }

    for (int n = 1; n < group_num_; ++n) {
      const int offset_s = num_omega_ * n;
      const int offset_k = (Nc_ * 2 - 1) * n;
      for (int nw = 0; nw < num_omega_; ++nw) {
        const double omega = (nw + 1) * d_omega;
        for (int nc = 0; nc < Nc_ * 2 - 1; nc++) {
          const double t_in_ps = (nc + 1 - Nc_) * dt_in_ps;
          const double cos_factor = cos(omega * t_in_ps);
          shc_i_[nw + offset_s] += ki_[nc + offset_k] * cos_factor;
          shc_o_[nw + offset_s] += ko_[nc + offset_k] * cos_factor;
        }
        shc_i_[nw + offset_s] *= 2.0 * dt_in_ps;
        shc_o_[nw + offset_s] *= 2.0 * dt_in_ps;
      }
    }
  } else {
    for (int nc = 0; nc < Nc_ * 2 - 1; ++nc) {
      const double hann_window = (cos(PI * (nc + 1 - Nc_) / Nc_) + 1.0) * 0.5;
      ki_[nc] *= hann_window;
      ko_[nc] *= hann_window;
    }

    for (int nw = 0; nw < num_omega_; ++nw) {
      const double omega = (nw + 1) * d_omega;
      for (int nc = 0; nc < Nc_ * 2 - 1; nc++) {
        const double t_in_ps = (nc + 1 - Nc_) * dt_in_ps;
        const double cos_factor = cos(omega * t_in_ps);
        shc_i_[nw] += ki_[nc] * cos_factor;
        shc_o_[nw] += ko_[nc] * cos_factor;
      }
      shc_i_[nw] *= 2.0 * dt_in_ps;
      shc_o_[nw] *= 2.0 * dt_in_ps;
    }
  }
}

void SHC::post_run(
  const int number_of_steps, const double time_step, Integrate& integrate, Atom& atom, Box& box)
{
  if (!compute_) {
    return;
  }

  const double dt_in_ps = time_step * sample_interval_ * TIME_UNIT_CONVERSION / 1000.0;
  const double d_omega = max_omega_ / num_omega_;

  FILE* fid = my_fopen("shc.out", "a");
  fprintf(
    fid, "# compute_shc %d %d %d %d %g", sample_interval_, Nc_, direction_, num_omega_, max_omega_);
  if (group_method_ >= 0)
    fprintf(fid, " group %d %d", group_method_, group_id_);
  fprintf(fid, "\n");
  fprintf(fid, "# format_version 1\n");
  fprintf(fid, "# num_atoms %d\n", atom.number_of_atoms);
  fprintf(
    fid,
    "# cell %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e\n",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);
  fprintf(fid, "# dt_output %.10e ps\n", dt_in_ps);
  fprintf(fid, "# num_correlation_rows %d\n", Nc_ * 2 - 1);
  fprintf(fid, "# num_frequency_rows %d\n", num_omega_);
  if (group_id_ == -1)
    fprintf(fid, "# num_output_groups %d\n", group_num_ - 1);
  fprintf(fid, "# columns_correlation time_ps ki ko\n");
  fprintf(fid, "# columns_shc omega_THz shc_i shc_o\n");

  average_k();
  find_shc(dt_in_ps, d_omega);
  if (group_id_ == -1) {
    for (int n = 1; n < group_num_; ++n) {
      const int offset_k = (Nc_ * 2 - 1) * n;
      // ki and ko are in units of A*eV/ps
      for (int nc = 0; nc < Nc_ * 2 - 1; ++nc) {
        fprintf(
          fid, "%g %g %g\n", (nc + 1 - Nc_) * dt_in_ps, ki_[nc + offset_k], ko_[nc + offset_k]);
      }
      const int offset_s = num_omega_ * n;
      // shc_i and shc_o are in units of A*eV = A*eV/ps/THz
      for (int nc = 0; nc < num_omega_; ++nc) {
        fprintf(
          fid, "%g %g %g\n", (nc + 1) * d_omega, shc_i_[nc + offset_s], shc_o_[nc + offset_s]);
      }
    }
  } else {
    for (int nc = 0; nc < Nc_ * 2 - 1; ++nc) {
      fprintf(fid, "%g %g %g\n", (nc + 1 - Nc_) * dt_in_ps, ki_[nc], ko_[nc]);
    }

    for (int nc = 0; nc < num_omega_; ++nc) {
      fprintf(fid, "%g %g %g\n", (nc + 1) * d_omega, shc_i_[nc], shc_o_[nc]);
    }
  }

  fflush(fid);
  fclose(fid);

  compute_ = 0;
  group_method_ = -1;
}

void SHC::parse(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  const int num_param = tokens.size();
  printf("Compute SHC.\n");
  compute_ = 1;

  if ((num_param != 6) && (num_param != 9)) {
    PRINT_INPUT_ERROR("compute_shc should have 5 or 8 parameters.");
  }

  if (!is_valid_int(tokens[1], &sample_interval_)) {
    PRINT_INPUT_ERROR("Sampling interval for SHC should be an integer.");
  }
  if (sample_interval_ < 1) {
    PRINT_INPUT_ERROR("Sampling interval for SHC should >= 1.");
  }
  if (sample_interval_ > 50) {
    PRINT_INPUT_ERROR("Sampling interval for SHC should <= 50 (trust me).");
  }
  printf("    sampling interval for SHC is %d.\n", sample_interval_);

  if (!is_valid_int(tokens[2], &Nc_)) {
    PRINT_INPUT_ERROR("Nc for SHC should be an integer.");
  }
  if (Nc_ < 100) {
    PRINT_INPUT_ERROR("Nc for SHC should >= 100 (trust me).");
  }
  if (Nc_ > 1000) {
    PRINT_INPUT_ERROR("Nc for SHC should <= 1000 (trust me).");
  }
  printf("    number of correlation data is %d.\n", Nc_);

  if (!is_valid_int(tokens[3], &direction_)) {
    PRINT_INPUT_ERROR("direction for SHC should be an integer.");
  }
  if (direction_ == 0) {
    printf("    transport direction is x.\n");
  } else if (direction_ == 1) {
    printf("    transport direction is y.\n");
  } else if (direction_ == 2) {
    printf("    transport direction is z.\n");
  } else {
    PRINT_INPUT_ERROR("Transport direction should be x or y or z.");
  }

  if (!is_valid_int(tokens[4], &num_omega_)) {
    PRINT_INPUT_ERROR("num_omega for SHC should be an integer.");
  }
  if (num_omega_ < 0) {
    PRINT_INPUT_ERROR("num_omega for SHC should >= 0.");
  }
  printf("    num_omega for SHC is %d.\n", num_omega_);

  if (!is_valid_real(tokens[5], &max_omega_)) {
    PRINT_INPUT_ERROR("max_omega for SHC should be a number.");
  }
  if (max_omega_ <= 0) {
    PRINT_INPUT_ERROR("max_omega for SHC should > 0.");
  }
  printf("    max_omega for SHC is %g.\n", max_omega_);

  for (int k = 6; k < num_param; k++) {
    if (tokens[k] == "group") {
      parse_group(tokens, true, groups, k, group_method_, group_id_);
    } else {
      PRINT_INPUT_ERROR("Unrecognized argument in compute_shc.\n");
    }
  }

  if (group_id_ == -1) {
    printf(
      "    compute SHC for all group IDs except for group ID 0 in grouping method %d.\n",
      group_method_);
  }
  if (group_id_ < -1) {
    PRINT_INPUT_ERROR("group ID should >= -1 for computing SHC.");
  }
}

SHC::SHC(const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  parse(tokens, groups);
  action_name = "compute_shc";
}
