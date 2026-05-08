#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <arm_neon.h>

void gauss_serial(float *A, int n) {
    for (int k = 0; k < n; k++) {
        float pivot = A[k * n + k];
        for (int j = k + 1; j < n; j++) {
            A[k * n + j] /= pivot;
        }
        A[k * n + k] = 1.0f;
        for (int i = k + 1; i < n; i++) {
            float factor = A[i * n + k];
            for (int j = k + 1; j < n; j++) {
                A[i * n + j] -= factor * A[k * n + j];
            }
            A[i * n + k] = 0.0f;
        }
    }
}

void gauss_neon(float *A, int n) {
    for (int k = 0; k < n; k++) {
        float pivot = A[k * n + k];
        float32x4_t vpivot = vdupq_n_f32(pivot);
        int j;
        for (j = k + 1; j <= n - 4; j += 4) {
            float32x4_t vrow = vld1q_f32(&A[k * n + j]);
            vrow = vdivq_f32(vrow, vpivot);
            vst1q_f32(&A[k * n + j], vrow);
        }
        for (; j < n; j++) {
            A[k * n + j] /= pivot;
        }
        A[k * n + k] = 1.0f;
        for (int i = k + 1; i < n; i++) {
            float factor = A[i * n + k];
            float32x4_t vfactor = vdupq_n_f32(factor);
            for (j = k + 1; j <= n - 4; j += 4) {
                float32x4_t vrow_k = vld1q_f32(&A[k * n + j]);
                float32x4_t vrow_i = vld1q_f32(&A[i * n + j]);
                vrow_i = vsubq_f32(vrow_i, vmulq_f32(vfactor, vrow_k));
                vst1q_f32(&A[i * n + j], vrow_i);
            }
            for (; j < n; j++) {
                A[i * n + j] -= factor * A[k * n + j];
            }
            A[i * n + k] = 0.0f;
        }
    }
}

int check_result(float *A, int n) {
    for (int i = 0; i < n; i++)
        if (fabsf(A[i * n + i] - 1.0f) > 0.01f) return 0;
    for (int i = 1; i < n; i++)
        for (int j = 0; j < i; j++)
            if (fabsf(A[i * n + j]) > 0.01f) return 0;
    return 1;
}

int main() {
    int sizes[] = {128, 256, 512, 1024};
    int num_tests = 4;

    printf("Gauss Elimination - Serial vs NEON\n");
    printf("==================================\n\n");

    for (int t = 0; t < num_tests; t++) {
        int n = sizes[t];
        printf("Matrix size: %d x %d\n", n, n);

        float *A1 = (float *)malloc(n * n * sizeof(float));
        float *A2 = (float *)malloc(n * n * sizeof(float));

        srand(42);
        for (int i = 0; i < n * n; i++) {
            A1[i] = (float)(rand()) / RAND_MAX * 10.0f;
            A2[i] = A1[i];
        }

        clock_t start = clock();
        gauss_serial(A1, n);
        clock_t end = clock();
        double t_ser = (double)(end - start) / CLOCKS_PER_SEC;

        start = clock();
        gauss_neon(A2, n);
        end = clock();
        double t_neon = (double)(end - start) / CLOCKS_PER_SEC;

        printf("  Serial: %.4f s  |  NEON: %.4f s", t_ser, t_neon);
        printf("  |  Speedup: %.2fx", t_ser / t_neon);
        printf("  |  Result: %s\n",
               (check_result(A1, n) && check_result(A2, n)) ? "OK" : "FAIL");

        free(A1);
        free(A2);
    }
    return 0;
}