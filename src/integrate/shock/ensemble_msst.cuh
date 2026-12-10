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

#pragma once
#include "integrate/ensemble.cuh"
#include "utilities/common.cuh"
#include "utilities/read_file.cuh"
#include <math.h>
#include <string>
#include <vector>

class Ensemble_MSST : public Ensemble
{
public:
  Ensemble_MSST(const std::vector<std::string>& tokens);

  void initialize_run(
    const double time_step, Atom& atom, Box& box, const std::vector<Group>& group) override;

  void initialize_before_first_step(
    const double time_step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force) override;

private:
  void remap(const double dilation, Box& box, Atom& atom);
  void
  init(const Box& box, const std::vector<Group>& group, Atom& atom, GPU_Vector<double>& thermo);
  void find_thermo(
    const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo);
  void get_omega();
  void get_conserved(
    const Box& box, const std::vector<Group>& group, const Atom& atom, GPU_Vector<double>& thermo);
  void get_vsum(const Atom& atom);
  void msst_v(Atom& atom);

  int N_;
  int shock_direction_;
  double initial_time_step_;
  double dthalf_;
  double vs_;
  double qmass_;
  double mu_;
  double p0_;
  double v0_;
  double e0_;
  bool p0_given_ = false;
  bool v0_given_ = false;
  bool e0_given_ = false;
  double p_current_;
  double dhugo_, dray_;
  double tscale_ = 0;
  double omega_;
  double total_mass_ = 0;
  double etotal_;
  double ke_;

public:
  double temperature;

private:
  double e_conserved_, e_msst_;
  double vol_;
  const double kB_ = 8.617333262e-5;
  std::vector<double> thermo_cpu_;
  GPU_Vector<double> gpu_vsum_;
  GPU_Vector<double> gpu_v_backup_;
};
