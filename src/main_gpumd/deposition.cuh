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
The Deposition class splits a run.in file into sub-run input files according to
the deposition keyword and performs atom insertion between consecutive sub-runs.
------------------------------------------------------------------------------*/

#pragma once
#include <random>
#include <string>
#include <vector>

class RunInput;

class Deposition
{
public:
  void initialize(const RunInput& run_input);
  RunInput prepare_subrun(int run_idx);
  bool has_deposition(const RunInput& run_input);

private:
  std::vector<std::vector<std::string>> subrun_lines_;

  int interval_ = 0;
  int direction_ = 2;

public:
  int num_subruns = 0;

private:
  double height_min_ = 0.0;
  double height_max_ = 0.0;
  bool has_height_range_ = false;
  std::vector<int> atom_types_;
  std::vector<std::string> atom_symbols_;
  std::vector<int> num_atoms_;
  std::vector<double> velocities_;
  std::vector<double> masses_;
  bool has_file_ = false;
  std::string add_atom_file_;
  double file_velocity_ = 0.0;
  bool has_file_velocity_ = false;
  struct FileAtom {
    int type;
    double pos[3];
    double vel[3];
    double mass;
  };
  std::vector<FileAtom> file_atoms_;

  static void copy_file(const std::string& in_file, const std::string& out_file);
  void parse_deposition(const std::vector<std::string>& tokens);
  void analyze_run(const RunInput& run_input);
  void deposit(const std::string& in_xyz, const std::string& out_xyz);
  void read_file_atoms();
  void initialize_rng();

  std::vector<int> deposited_groups_;
  std::mt19937 rng_;
  int deposition_count_ = 0;
  bool has_group_ = false;
  bool has_vel_ = false;
  bool has_mass_ = false;
};
