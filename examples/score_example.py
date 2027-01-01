"""Standalone Python 3 verification of the six active CodeCXR feature terms on one example."""

from math import exp, isclose

# Each entry holds (feature_value, training_mean, training_sd, fitted_weight).
MEASUREMENTS = {
    "asymmetry": (
        0.5995498895645142,
        0.20382118080004427,
        0.10857951453992536,
        0.36515878645370353,
    ),
    "heart_border_loss": (
        0.8196490406990051,
        0.7704447350750449,
        0.08369107502138531,
        0.4084010397763413,
    ),
    "mid_vs_apex_excess": (
        0.16699165105819702,
        -0.05881406801140166,
        0.15340186968161507,
        0.45116609926221035,
    ),
    "bilateral_density": (
        0.4078187048435211,
        0.22687558134123587,
        0.09338317472504347,
        0.2833595375151374,
    ),
    "perihilar_density": (
        0.7943514585494995,
        0.3778632414602952,
        0.12638778747570215,
        0.07212013131302591,
    ),
    "airspace_homogenization": (
        -0.09790617227554321,
        -0.09679031648302941,
        0.019230620394405068,
        0.16225010787749478,
    ),
}
BIAS = -1.476146265397912


def compute_score(use_mean=()):
    """Compute per-feature contributions, total logit, and sigmoid probability."""
    terms = {}
    for name, (value, mean, sd, weight) in MEASUREMENTS.items():
        if name in use_mean:
            value = mean
        terms[name] = weight * (value - mean) / sd
    logit = BIAS + sum(terms.values())
    return terms, logit, 1.0 / (1.0 + exp(-logit))


if __name__ == "__main__":
    terms, logit, probability = compute_score()
    for name, term in terms.items():
        print(f"{name:28s} {term:+.4f}")
    print(f"Intercept {BIAS:+.4f}   Logit {logit:+.4f}   Probability {probability:.4f}")
    assert isclose(logit, 1.53622581126375)
    print(
        "With asymmetry set to training mean:",
        round(compute_score({"asymmetry"})[2], 4),
    )
