"""The Ci->gram bridge uses the inventory's published specific activities.

Checked against physics, not against the table itself: every published value is compared with
ln2 * N_A / (T_half * A), and the differences must be exactly the documented ones.
"""
import math

import pytest

import reference_data as rd

# Nuclides whose published value differs from the half-life value by more than 0.5 %, and the
# published / half-life ratio expected for each (older half-life evaluation in the inventory).
DOCUMENTED = {"79Se": 1.128, "229Th": 1.080, "93Zr": 1.073, "151Sm": 1.052, "94Nb": 1.015,
              "63Ni": 1.012, "232U": 0.987, "99Tc": 0.991, "3H": 0.995}


def test_every_ci_nuclide_has_a_published_value_or_is_a_disclosed_pair():
    missing = [n for n in rd.NUCLIDE_HALF_LIFE_YEARS if n not in rd.PUBLISHED_SPECIFIC_ACTIVITY_CI_PER_G]
    assert sorted(missing) == ["239/240Pu", "243/244Cm"]


@pytest.mark.parametrize("nuclide", sorted(n for n in rd.PUBLISHED_SPECIFIC_ACTIVITY_CI_PER_G if "/" not in n))
def test_published_value_agrees_with_the_half_life(nuclide):
    published = rd.PUBLISHED_SPECIFIC_ACTIVITY_CI_PER_G[nuclide]
    physics = rd.SPECIFIC_ACTIVITY_CI_PER_G[nuclide]
    ratio = published / physics
    if nuclide in DOCUMENTED:
        assert ratio == pytest.approx(DOCUMENTED[nuclide], abs=0.003), nuclide
    else:
        assert ratio == pytest.approx(1.0, abs=0.005), nuclide


def test_ce144_pair_is_the_equilibrium_activity_per_gram_of_ce144():
    # 144Ce (284.91 d) feeds 144Pr (17.28 min): in equilibrium the pair carries twice 144Ce's
    # activity, all of it per gram of 144Ce.
    ce = math.log(2) * rd.AVOGADRO / (284.91 * 86400.0 * 144.0) / rd.CI_TO_BQ
    assert rd.PUBLISHED_SPECIFIC_ACTIVITY_CI_PER_G["144Ce/Pr"] == pytest.approx(2.0 * ce, rel=0.002)


def test_the_bridge_uses_the_published_value():
    for nuclide in ("79Se", "137Cs", "144Ce/Pr", "Cs-137"):
        key = rd.canonical_nuclide_label(nuclide)
        assert rd.nuclide_grams_per_ci(nuclide) == pytest.approx(1.0 / rd.PUBLISHED_SPECIFIC_ACTIVITY_CI_PER_G[key])
    assert rd.nuclide_grams_per_ci("239/240Pu") is None
    assert rd.nuclide_grams_per_ci("243/244Cm") is None
