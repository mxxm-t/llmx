// erfc(z) by a Chebyshev fit, fractional error below 1.2e-7 everywhere, so the tail of the normal CDF keeps its digits.
float erfc_of(float z) {
    float a = abs(z), t = 1.0 / (1.0 + 0.5 * a);
    float q = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
    float r = t * exp(q - a * a);
    return z >= 0.0 ? r : 2.0 - r;
}
