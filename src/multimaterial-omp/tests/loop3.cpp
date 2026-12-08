#include <limits>

#include "../full_matrix.cpp"

int main() {
  constexpr int width = 3, height = 3, cells = width * height, mats = 3;
  constexpr int center = width + 1, above = 1;
  constexpr int isolated = 1, paired = 2;
  double x[cells], y[cells], volume[cells], n[mats] = {1, 1, 1};
  double cc_rho[cells * mats]{}, cc_vf[cells * mats]{}, cc_t[cells * mats]{};
  double cc_p[cells * mats]{}, cc_avg[cells * mats]{}, cc_cell_avg[cells]{};
  double mc_rho[cells * mats]{}, mc_vf[cells * mats]{}, mc_t[cells * mats]{};
  double mc_p[cells * mats]{}, mc_avg[cells * mats]{}, mc_cell_avg[cells]{};

  for (int c = 0; c < cells; ++c) {
    x[c] = c % width;
    y[c] = c / width;
    volume[c] = 1.0;
    const auto set_mat = [&](int mat, double fraction) {
      cc_vf[c * mats + mat] = mc_vf[mat * cells + c] = fraction;
      cc_rho[c * mats + mat] = mc_rho[mat * cells + c] = 2.0;
      cc_t[c * mats + mat] = mc_t[mat * cells + c] = 1.0;
    };
    set_mat(0, c == center ? 0.5 : c == above ? 0.75 : 1.0);
    if (c == center) set_mat(isolated, 0.25);
    if (c == center || c == above) set_mat(paired, 0.25);
  }

  full_data cc{width, height, mats, cc_rho, cc_avg, cc_p, cc_vf, cc_t,
               volume, x, y, n, cc_cell_avg};
  full_data mc{width, height, mats, mc_rho, mc_avg, mc_p, mc_vf, mc_t,
               volume, x, y, n, mc_cell_avg};
  full_matrix_cell_centric(cc);
  full_matrix_material_centric(cc, mc);

  // The isolated material contributes zero. The other material sees its
  // one neighbor at unit distance, whose density is 2.
  if (cc_avg[center * mats + isolated] != 0.0 ||
      mc_avg[isolated * cells + center] != 0.0 ||
      cc_avg[center * mats + paired] != 2.0 ||
      mc_avg[paired * cells + center] != 2.0 ||
      !full_matrix_check_results(cc, mc)) {
    fprintf(stderr, "Unexpected Loop 3 result for isolated or paired material\n");
    return 1;
  }
  cc_avg[center * mats + isolated] = std::numeric_limits<double>::quiet_NaN();
  if (full_matrix_check_results(cc, mc)) {
    fprintf(stderr, "Loop 3 validator accepted NaN\n");
    return 1;
  }
  cc_avg[center * mats + isolated] = 0.0;
  mc_avg[isolated * cells + center] = std::numeric_limits<double>::infinity();
  if (full_matrix_check_results(cc, mc)) {
    fprintf(stderr, "Loop 3 validator accepted infinity\n");
    return 1;
  }
  puts("Loop 3 regression passed (the NaN and infinity rejections above are expected).");
  return 0;
}
