#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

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

int check_result(float *A, int n) {
    for (int i = 0; i < n; i++) {
        if (fabsf(A[i * n + i] - 1.0f) > 0.01f) return 0;
    }
    for (int i = 1; i < n; i++) {
        for (int j = 0; j < i; j++) {
            if (fabsf(A[i * n + j] - 0.0f) > 0.01f) return 0;
        }
    }
    return 1;
}

int main() {
    int sizes[] = {128, 256, 512, 1024};
    int num_tests = 4;

    printf("=======================================\n");
    printf("   高斯消去 串行版 正确性验证\n");
    printf("=======================================\n\n");

    for (int t = 0; t < num_tests; t++) {
        int n = sizes[t];
        float *A = (float *)malloc(n * n * sizeof(float));

        srand(42);
        for (int i = 0; i < n * n; i++) {
            A[i] = (float)(rand()) / RAND_MAX * 10.0f;
        }

        clock_t start = clock();
        gauss_serial(A, n);
        clock_t end = clock();
        double elapsed = (double)(end - start) / CLOCKS_PER_SEC;

        int ok = check_result(A, n);
        printf("n = %4d  |  时间: %.4f s  |  结果: %s\n",
               n, elapsed, ok ? "正确" : "错误");

        free(A);
    }

    printf("\n全部正确 = 代码没问题，可以继续下一步\n");
    return 0;
}
