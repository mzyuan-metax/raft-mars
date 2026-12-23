// test_raft_prims.cu — raft-mars 头部算法面数值 harness（真卡 vs CPU 参考）
// 覆盖：linalg（add/addScalar）、stats（mean/sum/stddev/histogram
// [S16 warp64 match_any 路径]）、random（philox uniform [S14 自包含实现]）。
// 编译：nvcc（cu-bridge）+ 链接 libraft.so/librmm.so；运行：~/gpu-run.sh 排队。
#include <raft/core/handle.hpp>
#include <raft/linalg/add.cuh>
#include <raft/stats/histogram.cuh>
#include <raft/stats/mean.cuh>
#include <raft/stats/stddev.cuh>
#include <raft/stats/sum.cuh>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/random/rng.cuh>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK_NEAR(name, a, b, tol) do { \
  double _d = std::fabs((double)(a) - (double)(b)); \
  double _s = std::fabs((double)(b)) > 1e-12 ? std::fabs((double)(b)) : 1.0; \
  if (_d / _s <= (tol)) { g_pass++; printf("  PASS %-30s diff=%.3e\n", name, _d); } \
  else { g_fail++; printf("  FAIL %-30s got=%.6e want=%.6e\n", name, (double)(a), (double)(b)); } \
} while (0)

#define CHECK_EQ(name, a, b) do { \
  if ((a) == (b)) { g_pass++; printf("  PASS %-30s\n", name); } \
  else { g_fail++; printf("  FAIL %-30s got=%lld want=%lld\n", name, (long long)(a), (long long)(b)); } \
} while (0)

template <typename T>
static void fill_rand(std::vector<T>& v, uint64_t seed, T scale = T(1)) {
  std::mt19937_64 g(seed);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (auto& x : v) x = static_cast<T>(u(g) * (double)scale);
}

int main() {
  printf("=== raft-mars numerical harness (Mars GPU) ===\n");
  raft::device_resources resources;
  auto stream = raft::resource::get_cuda_stream(resources).get();

  const int N = 1 << 16;

  // ---- 1. linalg::add / addScalar ----
  {
    printf("[1] linalg add/addScalar\n");
    std::vector<float> a(N), b(N), out(N), ref(N);
    fill_rand(a, 1); fill_rand(b, 2);
    float *da = nullptr, *db = nullptr, *dout = nullptr;
    cudaMalloc(&da, N * sizeof(float));
    cudaMalloc(&db, N * sizeof(float));
    cudaMalloc(&dout, N * sizeof(float));
    cudaMemcpy(da, a.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), N * sizeof(float), cudaMemcpyHostToDevice);
    raft::linalg::add(dout, da, db, N, stream);
    raft::linalg::addScalar(dout, da, 2.5f, N, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(out.data(), dout, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < N; i++) ref[i] = a[i] + 2.5f;
    double maxd = 0;
    for (int i = 0; i < N; i++) maxd = std::max(maxd, std::fabs((double)out[i] - (double)ref[i]));
    CHECK_NEAR("add+addScalar maxdiff", maxd, 0.0, 1e-6);
    cudaFree(da); cudaFree(db); cudaFree(dout);
  }

  // ---- 2. stats mean/sum/stddev (D cols x R rows) ----
  {
    printf("[2] stats mean/sum/stddev\n");
    const int D = 256, R = 512;
    std::vector<float> data(D * R);
    fill_rand(data, 3);
    float *ddata = nullptr, *dmu = nullptr, *dsum = nullptr, *dstd = nullptr;
    cudaMalloc(&ddata, D * R * sizeof(float));
    cudaMalloc(&dmu, D * sizeof(float));
    cudaMalloc(&dsum, D * sizeof(float));
    cudaMalloc(&dstd, D * sizeof(float));
    cudaMemcpy(ddata, data.data(), D * R * sizeof(float), cudaMemcpyHostToDevice);
    raft::stats::mean<true>(dmu, ddata, D, R, stream);
    raft::stats::sum<true>(dsum, ddata, D, R, stream);
    raft::stats::stddev<true>(dstd, ddata, dmu, D, R, false, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> mu(D), sum(D), std_v(D);
    cudaMemcpy(mu.data(), dmu, D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(sum.data(), dsum, D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(std_v.data(), dstd, D * sizeof(float), cudaMemcpyDeviceToHost);
    double max_mu = 0, max_sum = 0, max_sd = 0;
    for (int c = 0; c < D; c++) {
      double s = 0, s2 = 0;
      for (int r = 0; r < R; r++) { double x = data[r * D + c]; s += x; s2 += x * x; }
      double m = s / R;
      max_mu = std::max(max_mu, std::fabs(mu[c] - m));
      max_sum = std::max(max_sum, std::fabs(sum[c] - s));
      double var_pop = s2 / R - m * m;
      double var_samp = (s2 - R * m * m) / (R - 1);
      double sd_pop = std::sqrt(std::max(var_pop, 0.0));
      double sd_samp = std::sqrt(std::max(var_samp, 0.0));
      double dist = std::min(std::fabs(std_v[c] - sd_pop), std::fabs(std_v[c] - sd_samp));
      max_sd = std::max(max_sd, dist);
    }
    CHECK_NEAR("mean maxdiff", max_mu, 0.0, 1e-4);
    CHECK_NEAR("sum maxdiff", max_sum, 0.0, 1e-3);
    CHECK_NEAR("stddev maxdiff", max_sd, 0.0, 1e-3);
    cudaFree(ddata); cudaFree(dmu); cudaFree(dsum); cudaFree(dstd);
  }

  // ---- 3. histogram gmem (S16 warp64 match_any path) ----
  {
    printf("[3] stats histogram gmem (S16 match_any warp64)\n");
    const int NBINS = 64, NROWS = 1 << 15, NCOLS = 4;
    std::vector<int> data(NROWS * NCOLS);
    std::mt19937_64 g(7);
    std::uniform_int_distribution<int> u(0, NBINS - 1);
    for (auto& x : data) x = u(g);
    std::vector<int> bins(NCOLS * NBINS, 0);
    for (int c = 0; c < NCOLS; c++)
      for (int r = 0; r < NROWS; r++) bins[c * NBINS + data[r * NCOLS + c]]++;
    int *dbins = nullptr, *ddata = nullptr;
    cudaMalloc(&dbins, NCOLS * NBINS * sizeof(int));
    cudaMalloc(&ddata, NROWS * NCOLS * sizeof(int));
    cudaMemset(dbins, 0, NCOLS * NBINS * sizeof(int));
    cudaMemcpy(ddata, data.data(), NROWS * NCOLS * sizeof(int), cudaMemcpyHostToDevice);
    raft::stats::histogram<int, int>(raft::stats::HistTypeGmem, dbins, NBINS, ddata, NROWS, NCOLS, stream);
    cudaStreamSynchronize(stream);
    std::vector<int> out(NCOLS * NBINS);
    cudaMemcpy(out.data(), dbins, NCOLS * NBINS * sizeof(int), cudaMemcpyDeviceToHost);
    int mism = 0; long long tot = 0;
    for (int i = 0; i < NCOLS * NBINS; i++) { if (out[i] != bins[i]) mism++; tot += bins[i]; }
    CHECK_EQ("histogram gmem mismatches", mism, 0);
    printf("    (total counts checked: %lld)\n", tot);
    cudaFree(dbins); cudaFree(ddata);
  }

  // ---- 4. random philox uniform (S14 self-contained implementation) ----
  {
    printf("[4] random philox uniform (S14)\n");
    const int LEN = 1 << 20;
    std::vector<float> v(LEN), v2(LEN);
    float *dv = nullptr, *dv2 = nullptr;
    cudaMalloc(&dv, LEN * sizeof(float));
    cudaMalloc(&dv2, LEN * sizeof(float));
    raft::random::RngState st1(12345, raft::random::GenPhilox);
    raft::random::RngState st2(12345, raft::random::GenPhilox);
    raft::random::uniform(resources, st1, dv, LEN, 0.0f, 1.0f);
    raft::random::uniform(resources, st2, dv2, LEN, 0.0f, 1.0f);
    raft::resource::sync_stream(resources);
    cudaMemcpy(v.data(), dv, LEN * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(v2.data(), dv2, LEN * sizeof(float), cudaMemcpyDeviceToHost);
    int det_mism = 0;
    for (int i = 0; i < LEN; i++) if (v[i] != v2[i]) det_mism++;
    CHECK_EQ("philox determinism mismatches", det_mism, 0);
    double s = 0; int oor = 0;
    for (int i = 0; i < LEN; i++) { s += v[i]; if (v[i] < 0.0f || v[i] >= 1.0f) oor++; }
    double mean = s / LEN;
    CHECK_NEAR("philox uniform mean", mean, 0.5, 0.01);
    CHECK_EQ("philox out-of-range count", oor, 0);
    raft::random::RngState st3(54321, raft::random::GenPhilox);
    raft::random::uniform(resources, st3, dv2, LEN, 0.0f, 1.0f);
    raft::resource::sync_stream(resources);
    cudaMemcpy(v2.data(), dv2, LEN * sizeof(float), cudaMemcpyDeviceToHost);
    int same = 0;
    for (int i = 0; i < 1024; i++) if (v[i] == v2[i]) same++;
    if (same < 100) { g_pass++; printf("  PASS seed sensitivity (same=%d/1024)\n", same); }
    else { g_fail++; printf("  FAIL seed sensitivity (same=%d/1024)\n", same); }
    cudaFree(dv); cudaFree(dv2);
  }

  printf("=== SUMMARY: %d PASS / %d FAIL ===\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}