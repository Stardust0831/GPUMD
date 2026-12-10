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
#include "integrate/ensemble_mttk.cuh"
#include <string>
#include <vector>

class Ensemble_NPHug : public Ensemble_MTTK
{
public:
  Ensemble_NPHug(const std::vector<std::string>& tokens);
  Ensemble_NPHug(void);

private:
  double p0_, v0_, e0_, e_current_, v_current_, p_nphug_current_;
  bool p0_given_ = false;
  bool v0_given_ = false;
  bool e0_given_ = false;
  double thermo_info_[8];
  int uniaxial_compress_;
  double dhugo_;

  void get_target_temp(
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo) override;
  void get_thermo(
    const std::vector<Group>& group, const Box& box, const Atom& atom, GPU_Vector<double>& thermo);
  void init_mttk(
    const std::vector<Group>& group,
    const Box& box,
    const Atom& atom,
    GPU_Vector<double>& thermo) override;
};
