// probe_spmm_direct.cpp — hcsparseSpMM 配置矩阵直接探测（经桥 cusparse API）
#include <cusparse.h>
#include <cuda_runtime.h>
#include <cstdio>

#define TRY(st) do { hcsparseStatus_t s_ = (st); \
  printf("  status=%d (%s)\n", (int)s_, s_ == HCSparseStatusSuccess0 ? "success" : "ERR"); } while(0)

int main() {
  cusparseHandle_t h;
  cusparseCreate(&h);
  const int M = 3, N = 3, K = 2, NNZ = 3;
  int h_ro[4] = {0, 1, 2, 3};
  int h_ci[3] = {0, 1, 2};
  float h_val[3] = {1.0f, 2.0f, 3.0f};
  float h_x[6] = {1, 2, 3, 4, 5, 6};
  int *d_ro, *d_ci; float *d_val, *d_x, *d_y;
  cudaMalloc(&d_ro, 4 * sizeof(int)); cudaMalloc(&d_ci, 3 * sizeof(int));
  cudaMalloc(&d_val, 3 * sizeof(float)); cudaMalloc(&d_x, 6 * sizeof(float));
  cudaMalloc(&d_y, 6 * sizeof(float));
  cudaMemcpy(d_ro, h_ro, 4 * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ci, h_ci, 3 * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_val, h_val, 3 * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, h_x, 6 * sizeof(float), cudaMemcpyHostToDevice);
  cusparseSpMatDescr_t matA;
  cusparseCreateCsr(&matA, M, N, NNZ, d_ro, d_ci, d_val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
  cusparseDnMatDescr_t matX, matY;
  cusparseCreateDnMat(&matX, M, K, K, d_x, CUDA_R_32F, CUSPARSE_ORDER_ROW);
  cusparseCreateDnMat(&matY, M, K, K, d_y, CUDA_R_32F, CUSPARSE_ORDER_ROW);
  float alpha = 1.0f, beta = 0.0f;
  cudaStream_t stream; cudaStreamCreate(&stream);
  struct { const char* name; cusparseOperation_t ox, oy; int alg; } cfgs[] = {
    {"TN DEFAULT(0)", CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, 0},
    {"TN CSR_ALG1(4)", CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, 4},
    {"TN CSR_ALG2(6)", CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, 6},
    {"TN CSR_ALG3(12)", CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, 12},
    {"TT CSR_ALG1(4)", CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_TRANSPOSE, 4},
  };
  for (auto& c : cfgs) {
    printf("%s:\n", c.name);
    size_t buf = 0;
    cusparseStatus_t st1 = cusparseSpMM_bufferSize(h, c.ox, c.oy, &alpha, matA, matX, &beta, matY,
                                                    CUDA_R_32F, (hcsparseSpMMAlg_t)c.alg, &buf);
    printf("  bufferSize status=%d\n", (int)st1);
    if (st1 != 0) continue;
    void* dbuf = nullptr; cudaMalloc(&dbuf, buf ? buf : 1);
    cusparseStatus_t st2 = cusparseSpMM(h, c.ox, c.oy, &alpha, matA, matX, &beta, matY,
                                         CUDA_R_32F, (hcsparseSpMMAlg_t)c.alg, dbuf);
    printf("  SpMM status=%d\n", (int)st2);
    cudaFree(dbuf);
  }

  // CSC-based alternative: A^T (CSR) == (A^T stored as CSC) via NN on CSC descriptor
  {
    printf("CSC-route (A^T as CSC, NN):\n");
    // A^T as CSC = A's transpose stored... test: opA=NON_TRANSPOSE on a CSC descriptor
    // representing A^T directly. For probe simplicity: build CSC of A^T = CSC rows/cols swapped.
    // A (3x3 CSR, 3 nnz: (0,0)=1,(1,1)=2,(2,2)=3) is diagonal -> A^T = A. Use CSC of A.
    int c_ro[4] = {0, 1, 2, 3};  // same (diagonal)
    int c_ci[3] = {0, 1, 2};
    cusparseSpMatDescr_t matCsc;
    cusparseCreateCsc(&matCsc, M, N, NNZ, c_ro, c_ci, d_val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F);
    size_t buf = 0;
    cusparseStatus_t st1 = cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE,
        CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matCsc, matX, &beta, matY,
        CUDA_R_32F, (hcsparseSpMMAlg_t)0, &buf);
    printf("  CSC bufferSize status=%d\n", (int)st1);
    if (st1 == 0) {
      void* dbuf = nullptr; cudaMalloc(&dbuf, buf ? buf : 1);
      cusparseStatus_t st2 = cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE,
          CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matCsc, matX, &beta, matY,
          CUDA_R_32F, (hcsparseSpMMAlg_t)0, dbuf);
      printf("  CSC NN SpMM status=%d\n", (int)st2);
      cudaFree(dbuf);
    }
  }
  return 0;
}
