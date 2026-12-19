#include <cmath>
#include <cstdio>
#include <vector>

// Exact FP64 verification of the Daleckii-Krein Non-Commutativity & Cancellation Theorem.
// Tests all 4 cases:
//   1. PS3-55 (2-stage deg 65 x deg 65), s1=1.0, s2=0.001
//   2. GNS step 1 -> 2 (Polar Express sf=1.05), s1=1.0, s2=0.001
//   3. GNS step 3 -> 4 (after reset=[2], Polar Express sf=1.05), s1=1.0, s2=0.030
//   4. GNS steps (1,2) -> 3 (no reset, Polar Express sf=1.05), s1=1.0, s2=0.001

struct Mat2 {
    double a00, a01, a10, a11;
};

static Mat2 mul(Mat2 A, Mat2 B) {
    return {
        A.a00 * B.a00 + A.a01 * B.a10,
        A.a00 * B.a01 + A.a01 * B.a11,
        A.a10 * B.a00 + A.a11 * B.a10,
        A.a10 * B.a01 + A.a11 * B.a11
    };
}

static Mat2 add(Mat2 A, Mat2 B) {
    return {A.a00 + B.a00, A.a01 + B.a01, A.a10 + B.a10, A.a11 + B.a11};
}

static Mat2 scale(Mat2 A, double s) {
    return {A.a00 * s, A.a01 * s, A.a10 * s, A.a11 * s};
}

static Mat2 trans(Mat2 A) {
    return {A.a00, A.a10, A.a01, A.a11};
}

static Mat2 symU(Mat2 A) { return {A.a00, A.a01, A.a01, A.a11}; }
static Mat2 symL(Mat2 A) { return {A.a00, A.a10, A.a10, A.a11}; }

static Mat2 eval_quintic_h(Mat2 R, double a, double b, double c) {
    Mat2 R2 = mul(R, R);
    Mat2 I = {1.0, 0.0, 0.0, 1.0};
    return add(scale(I, a), add(scale(R, b), scale(R2, c)));
}

static double scalar_quintic_h(double r, double a, double b, double c) {
    return a + r * (b + r * c);
}

struct Coeff { double a, b, c; };

static double ps3_c1_q(double r) {
    // Exact PS3-55 Circuit 1 polynomial h_1(r) with B[0] = r, B[w] = a*B[i]^2 + b*B[r] + c*I
    static const struct { int w, i, r; double a, b, c; } st[5] = {
        {1, 0, 0, -1, 1.0372630529657008, -0.0011080641835321228},
        {2, 1, 1, -169.7011946136095, 50.90200678616221, -0.0004999998950287138},
        {1, 2, 2, -1, 4.259459173066772, -2.9027674651455544},
        {2, 1, 2, 1, 0.6326518033906352, -3.1055845493128005},
        {0, 2, 0, 1, -0.5157563645706955, 0.5614111759107233},
    };
    double B[3] = {r, 0.0, 0.0};
    for (auto& s : st) B[s.w] = s.a * B[s.i] * B[s.i] + s.b * B[s.r] + s.c;
    return B[0];
}

static Mat2 ps3_c2_mat(Mat2 R) {
    static const struct { int w, i, r; double a, b, c; } st[5] = {
        {1, 0, 0, 7.281110320128563, -7.974535412410232, 0.041676558977155734},
        {2, 1, 1, 1, 2.6715673993971243, 1.495553622588639},
        {0, 2, 0, 1, -1.103759381672208, -0.3426296621352286},
        {1, 0, 1, 1, -0.39530569914337854, -1.172904844980118},
        {0, 1, 0, 1, 2.6713299568702316, 3.4991981111096626},
    };
    Mat2 B[3] = {R, {0,0,0,0}, {0,0,0,0}};
    Mat2 I = {1, 0, 0, 1};
    for (auto& s : st) {
        Mat2 sq = mul(B[s.i], B[s.i]);
        B[s.w] = add(scale(sq, s.a), add(scale(B[s.r], s.b), scale(I, s.c)));
    }
    return B[0];
}

static double ps3_c2_scalar(double r) {
    static const struct { int w, i, r; double a, b, c; } st[5] = {
        {1, 0, 0, 7.281110320128563, -7.974535412410232, 0.041676558977155734},
        {2, 1, 1, 1, 2.6715673993971243, 1.495553622588639},
        {0, 2, 0, 1, -1.103759381672208, -0.3426296621352286},
        {1, 0, 1, 1, -0.39530569914337854, -1.172904844980118},
        {0, 1, 0, 1, 2.6713299568702316, 3.4991981111096626},
    };
    double B[3] = {r, 0.0, 0.0};
    for (auto& s : st) B[s.w] = s.a * B[s.i] * B[s.i] + s.b * B[s.r] + s.c;
    return B[0];
}

template <typename Q2MatFn, typename Q2ScaFn>
void check_case(const char* name, double s1, double s2, double q1_1, double q1_2,
                Q2MatFn q2_mat, Q2ScaFn q2_sca) {
    const double delta = 1e-9;
    Mat2 X0 = {s1, 0.0, 0.0, s2};
    Mat2 Q1 = {q1_1, delta, delta, q1_2};
    Mat2 X1 = mul(Q1, X0);
    Mat2 R1 = mul(X1, trans(X1));
    Mat2 P2 = q2_mat(R1);

    // Closed-form Daleckii-Krein theorem
    double p11 = s1 * q1_1;
    double p12 = s2 * q1_2;
    double q21 = q2_sca(p11 * p11);
    double q22 = q2_sca(p12 * p12);
    double r1_off = s1 * p11 + s2 * p12;
    double dk = (q21 - q22) / (p11 * p11 - p12 * p12);

    double pred_left  = s1 * (q22 + dk * r1_off * q1_1); // (P2 Q1 X0)_{21} / delta
    double pred_right = s1 * (q21 + dk * r1_off * q1_2); // (Q1 P2 X0)_{21} / delta

    double meas_left  = mul(mul(P2, Q1), X0).a10 / delta;
    double meas_right = mul(mul(Q1, P2), X0).a10 / delta;
    double meas_symU  = mul(symU(mul(P2, Q1)), X0).a10 / delta;
    double meas_symL  = mul(symL(mul(P2, Q1)), X0).a10 / delta;

    // Also note symmetric mirroring of Q1 P2: symL(Q1 P2) == symU(P2 Q1)^T, its (2,1) is (Q1 P2)_{21} = pred_right!
    double meas_symL_bad = mul(symL(mul(Q1, P2)), X0).a10 / delta;
    double meas_symU_bad = mul(symU(mul(Q1, P2)), X0).a10 / delta;

    std::printf("%-26s | s1=%.3f s2=%.3f | q1=(%7.3f,%7.3f) q2=(%7.3f,%7.3f)\n",
                name, s1, s2, q1_1, q1_2, q21, q22);
    std::printf("  P2*Q1  (2,1)/d : meas %+13.6f  pred %+13.6f  (err %.2e)\n",
                meas_left, pred_left, std::abs(meas_left - pred_left));
    std::printf("  Q1*P2  (2,1)/d : meas %+13.6f  pred %+13.6f  (err %.2e)  ratio %.2fx\n",
                meas_right, pred_right, std::abs(meas_right - pred_right),
                std::abs(meas_right / meas_left));
    std::printf("  symU(P2*Q1)    : %+13.6f   symL(P2*Q1)    : %+13.6f\n", meas_symU, meas_symL);
    std::printf("  symL(Q1*P2)    : %+13.6f   symU(Q1*P2)    : %+13.6f\n\n", meas_symL_bad, meas_symU_bad);
}

int main() {
    static const Coeff raw[5] = {
        {8.28721201814563, -23.595886519098837, 17.300387312530933},
        {4.107059111542203, -2.9478499167379106, 0.5448431082926601},
        {3.9486908534822946, -2.908902115962949, 0.5518191394370137},
        {3.3184196573706015, -2.488488024314874, 0.51004894012372},
        {2.300652019954817, -1.6689039845747493, 0.4188073119525673},
    };
    Coeff g[5];
    double sf = 1.05;
    for (int i = 0; i < 5; ++i)
        g[i] = {raw[i].a / sf, raw[i].b / std::pow(sf, 3), raw[i].c / std::pow(sf, 5)};

    // 1. PS3-55
    check_case("PS3-55 (deg 65 x 65)", 1.0, 0.001, ps3_c1_q(1.0), ps3_c1_q(1e-6), ps3_c2_mat, ps3_c2_scalar);

    // 2. GNS step 1 -> 2
    check_case("GNS step 1 -> 2", 1.0, 0.001,
               scalar_quintic_h(1.0, g[0].a, g[0].b, g[0].c),
               scalar_quintic_h(1e-6, g[0].a, g[0].b, g[0].c),
               [&](Mat2 R){ return eval_quintic_h(R, g[1].a, g[1].b, g[1].c); },
               [&](double r){ return scalar_quintic_h(r, g[1].a, g[1].b, g[1].c); });

    // 3. GNS step 3 -> 4 (after reset=[2])
    auto after_2 = [&](double s) {
        for (int i = 0; i < 2; ++i) s = s * scalar_quintic_h(s * s, g[i].a, g[i].b, g[i].c);
        return s;
    };
    double s1_r = after_2(1.0), s2_r = after_2(0.001);
    check_case("GNS step 3 -> 4 (post-r)", s1_r, s2_r,
               scalar_quintic_h(s1_r * s1_r, g[2].a, g[2].b, g[2].c),
               scalar_quintic_h(s2_r * s2_r, g[2].a, g[2].b, g[2].c),
               [&](Mat2 R){ return eval_quintic_h(R, g[3].a, g[3].b, g[3].c); },
               [&](double r){ return scalar_quintic_h(r, g[3].a, g[3].b, g[3].c); });

    // 4. GNS steps (1,2) -> 3 (no reset)
    auto q12 = [&](double s) {
        double q1 = scalar_quintic_h(s * s, g[0].a, g[0].b, g[0].c);
        double s_next = s * q1;
        double q2 = scalar_quintic_h(s_next * s_next, g[1].a, g[1].b, g[1].c);
        return q1 * q2;
    };
    check_case("GNS (1,2)->3 (no reset)", 1.0, 0.001, q12(1.0), q12(0.001),
               [&](Mat2 R){ return eval_quintic_h(R, g[2].a, g[2].b, g[2].c); },
               [&](double r){ return scalar_quintic_h(r, g[2].a, g[2].b, g[2].c); });
    return 0;
}
