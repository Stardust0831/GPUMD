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
Major contributors:
  Shuning Pan: Initial implementation.
------------------------------------------------------------------------------*/

#include "extrapolation.cuh"
#include "utilities/gpu_macro.cuh"
#include <limits>

#define PRINT_RUNTIME_ERROR(text)                                                                  \
  do {                                                                                             \
    fprintf(stderr, "Runtime Error:\n");                                                           \
    fprintf(stderr, "    File:       %s\n", __FILE__);                                             \
    fprintf(stderr, "    Line:       %d\n", __LINE__);                                             \
    fprintf(stderr, "    Error text: %s\n", text);                                                 \
    exit(1);                                                                                       \
  } while (0)

__global__ void gpu_calculate_max_gamma(
  double* gamma_full, double* gamma, int number_of_particles, int B_size_per_atom)
{
  double a;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    gamma[i] = 0;
    for (int j = 0; j < B_size_per_atom; j++) {
      a = std::abs(gamma_full[i * B_size_per_atom + j]);
      if (a > gamma[i]) {
        gamma[i] = a;
      }
    }
  }
}

Extrapolation::Extrapolation(const std::vector<std::string>& tokens)
{
  action_name = "compute_extrapolation";
  const int num_params = tokens.size();
  int i = 1;
  while (i < num_params) {
    if (tokens[i] == "nep_file") {
      if (i + 1 >= num_params) {
        PRINT_INPUT_ERROR("Missing value for nep_file keyword.");
      }
      nep_file_name_ = tokens[i + 1];
      i += 2;
    } else if (tokens[i] == "asi_file") {
      if (i + 1 >= num_params) {
        PRINT_INPUT_ERROR("Missing value for asi_file keyword.");
      }
      asi_file_name_ = tokens[i + 1];
      i += 2;
    } else if (tokens[i] == "gamma_low") {
      if (i + 1 >= num_params) {
        PRINT_INPUT_ERROR("Missing value for gamma_low keyword.");
      }
      if (!is_valid_real(tokens[i + 1], &gamma_low_)) {
        PRINT_INPUT_ERROR("Wrong input for gamma_low.\n");
      }
      i += 2;
    } else if (tokens[i] == "gamma_high") {
      if (i + 1 >= num_params) {
        PRINT_INPUT_ERROR("Missing value for gamma_high keyword.");
      }
      if (!is_valid_real(tokens[i + 1], &gamma_high_)) {
        PRINT_INPUT_ERROR("Wrong input for gamma_high.\n");
      }
      i += 2;
    } else if (tokens[i] == "check_interval") {
      if (i + 1 >= num_params) {
        PRINT_INPUT_ERROR("Missing value for check_interval keyword.");
      }
      if (!is_valid_int(tokens[i + 1], &check_interval_)) {
        PRINT_INPUT_ERROR("Wrong input for check_interval.\n");
      }
      if (check_interval_ <= 0) {
        PRINT_INPUT_ERROR("check_interval should be positive.");
      }
      i += 2;
    } else if (tokens[i] == "dump_interval") {
      if (i + 1 >= num_params) {
        PRINT_INPUT_ERROR("Missing value for dump_interval keyword.");
      }
      if (!is_valid_int(tokens[i + 1], &dump_interval_)) {
        PRINT_INPUT_ERROR("Wrong input for dump_interval.\n");
      }
      if (dump_interval_ <= 0) {
        PRINT_INPUT_ERROR("dump_interval should be positive.");
      }
      i += 2;
    } else {
      PRINT_INPUT_ERROR("Wrong input parameter!");
    }
  }
  if (nep_file_name_.empty()) {
    PRINT_INPUT_ERROR("compute_extrapolation requires nep_file.");
  }
}

void Extrapolation::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  int N = atom.number_of_atoms;
  printf("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n");
  printf("Initializing extrapolation grade calculation...\n");
  nep_extrapolation_.reset(new NEP_Extrapolation(nep_file_name_.c_str(), atom));
  B_size_per_atom_ = nep_extrapolation_->get_B_size_per_atom();
  printf("The length of B vector for each atom: %d\n", B_size_per_atom_);
  if (N <= 0 || B_size_per_atom_ <= 0 || N > std::numeric_limits<int>::max() / B_size_per_atom_) {
    PRINT_INPUT_ERROR("Too many elements for the extrapolation array indices.");
  }
  gamma_full_.resize(static_cast<size_t>(N) * B_size_per_atom_);
  gamma_.resize(N);
  cpu_gamma_.resize(N);
  this->atom_ = &atom;
  this->box_ = &box;
  f_ = my_fopen("extrapolation_dump.xyz", "a");

  blas_A_.resize(N);
  blas_x_.resize(N);
  blas_y_.resize(N);
  cpu_blas_A_.assign(N, nullptr);
  asi_list_.clear();
  cpu_blas_x_.resize(N);
  cpu_blas_y_.resize(N);
  load_asi();
  for (int i = 0; i < N; i++) {
    const size_t offset = static_cast<size_t>(i) * B_size_per_atom_;
    cpu_blas_x_[i] = nep_extrapolation_->get_B_projection() + offset;
    cpu_blas_y_[i] = gamma_full_.data() + offset;
  }
  blas_A_.copy_from_host(cpu_blas_A_.data());
  blas_x_.copy_from_host(cpu_blas_x_.data());
  blas_y_.copy_from_host(cpu_blas_y_.data());

  gpublasCreate(&handle_);
  printf("gamma_low:      %f\n", gamma_low_);
  printf("gamma_high:     %f\n", gamma_high_);
  printf("check_interval: %d\n", check_interval_);
  printf("dump_interval:  %d\n", dump_interval_);
  printf("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n");
}

void Extrapolation::post_run(
  const int number_of_steps, const double time_step, Integrate& integrate, Atom& atom, Box& box)
{
  printf("Closing extrapolation dump file...\n");
  fclose(f_);
  gpublasDestroy(handle_);
};

void Extrapolation::load_asi()
{
  printf("Loading the Active Set Inversion file (ASI): %s\n", asi_file_name_.c_str());
  std::ifstream f(asi_file_name_);
  std::string token;
  if (f.is_open()) {
    while (f >> token) {
      const std::string element = token;
      const int type_of_atom = atom_->get_type(element);
      int shape1, shape2;
      if (!(f >> shape1 >> shape2) || shape1 <= 0 || shape2 <= 0) {
        PRINT_INPUT_ERROR("Invalid matrix dimensions in ASI file.");
      }
      if (type_of_atom >= 0 && (shape1 != B_size_per_atom_ || shape2 != B_size_per_atom_)) {
        PRINT_INPUT_ERROR("ASI matrix dimensions do not match the NEP projection size.");
      }
      const size_t B_size = static_cast<size_t>(shape1) * shape2;
      if (B_size > std::vector<double>().max_size()) {
        PRINT_INPUT_ERROR("ASI matrix is too large.");
      }
      printf(
        "    Loading the ASI of %s (%d): shape %d x %d, ",
        element.c_str(),
        type_of_atom,
        shape1,
        shape2);
      std::vector<double> cpu_asi(B_size);
      for (size_t i = 0; i < B_size; ++i) {
        if (!(f >> cpu_asi[i]) || !std::isfinite(cpu_asi[i])) {
          PRINT_INPUT_ERROR("Invalid or incomplete matrix data in ASI file.");
        }
      }
      if (B_size == 1) {
        printf("[%f]\n", cpu_asi[0]);
      } else {
        printf("[%f %f ... %f]\n", cpu_asi[0], cpu_asi[1], cpu_asi.back());
      }

      // ASI files may contain additional elements absent from the model.
      if (type_of_atom < 0)
        continue;
      asi_list_.emplace_back(B_size);
      auto& asi = asi_list_.back();
      asi.copy_from_host(cpu_asi.data());
      for (int j = 0; j < atom_->number_of_atoms; j++) {
        if (atom_->cpu_type[j] == type_of_atom) {
          cpu_blas_A_[j] = asi.data();
        }
      }
    }
    for (const auto* matrix : cpu_blas_A_) {
      if (matrix == nullptr) {
        PRINT_INPUT_ERROR("ASI file is missing a matrix for an atom type in model.xyz.");
      }
    }
    printf("ASI successfully loaded!\n");
    f.close();
  } else {
    PRINT_INPUT_ERROR("Fail to open ASI file!");
  }
}

void Extrapolation::end_of_step(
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
  if (step % check_interval_ == 0) {
    calculate_gamma();
    max_gamma_ = 0;
    for (int i = 0; i < atom.number_of_atoms; i++) {
      if (cpu_gamma_[i] > max_gamma_)
        max_gamma_ = cpu_gamma_[i];
    }
    if (max_gamma_ > gamma_high_) {
      dump();
      printf("Current step: %d, gamma = %f\n", step, max_gamma_);
      PRINT_RUNTIME_ERROR(
        "The extrapolation grade exceeds the upperlimit. Terminating the simulation.");
    }
    if (max_gamma_ >= gamma_low_) {
      if (step == 0 || step - last_dump_ >= dump_interval_) {
        last_dump_ = step;
        dump();
      }
    }
  }
}

void Extrapolation::calculate_gamma()
{
  int N = atom_->number_of_atoms;
  nep_extrapolation_->compute(*box_, atom_->position_per_atom);

  double alpha = 1.0, beta = 0.0;

#if defined(__CUDACC__) && (CUDA_VERSION < 12000)
  for (int i = 0; i < N; i++) {
    gpublasDgemv(
      handle_,
      GPUBLAS_OP_N,
      B_size_per_atom_,
      B_size_per_atom_,
      &alpha,
      cpu_blas_A_[i],
      B_size_per_atom_,
      cpu_blas_x_[i],
      1,
      &beta,
      cpu_blas_y_[i],
      1);
  }
#else
  gpublasDgemvBatched(
    handle_,
    GPUBLAS_OP_N,
    B_size_per_atom_,
    B_size_per_atom_,
    &alpha,
    blas_A_.data(),
    B_size_per_atom_,
    blas_x_.data(),
    1,
    &beta,
    blas_y_.data(),
    1,
    N);
#endif

  gpu_calculate_max_gamma<<<(N - 1) / 128 + 1, 128>>>(
    gamma_full_.data(), gamma_.data(), N, B_size_per_atom_);
  GPU_CHECK_KERNEL
  gamma_.copy_to_host(cpu_gamma_.data());
}

void Extrapolation::dump()
{
  const int num_atoms_total = atom_->number_of_atoms;
  atom_->position_per_atom.copy_to_host(atom_->cpu_position_per_atom.data());

  // line 1
  fprintf(f_, "%d\n", num_atoms_total);

  // line 2
  fprintf(f_, "max_gamma=%.8f", max_gamma_);

  // PBC
  fprintf(
    f_,
    " pbc=\"%c %c %c\"",
    box_->pbc_x ? 'T' : 'F',
    box_->pbc_y ? 'T' : 'F',
    box_->pbc_z ? 'T' : 'F');

  // box
  fprintf(
    f_,
    " Lattice=\"%.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f %.8f\"",
    box_->cpu_h[0],
    box_->cpu_h[3],
    box_->cpu_h[6],
    box_->cpu_h[1],
    box_->cpu_h[4],
    box_->cpu_h[7],
    box_->cpu_h[2],
    box_->cpu_h[5],
    box_->cpu_h[8]);

  fprintf(f_, " Properties=species:S:1:pos:R:3");
  fprintf(f_, ":gamma:R:1\n");

  // other lines
  for (int n = 0; n < num_atoms_total; n++) {
    fprintf(f_, "%s", atom_->get_symbol(n).c_str());
    for (int d = 0; d < 3; ++d) {
      fprintf(f_, " %.8f", atom_->cpu_position_per_atom[n + num_atoms_total * d]);
    }
    fprintf(f_, " %8f\n", cpu_gamma_[n]);
  }
}
