import numpy as np
import pytest

from src.doe import (
    ajuster,
    angle_pour_cible,
    angle_vers_code,
    anova,
    charger_essais,
    code_vers_angle,
    erreur_pure,
    tous_les_termes,
)

REDUIT = ["E", "P", "T", "ET", "PT"]


@pytest.fixture(scope="module")
def df():
    return charger_essais()


def test_plan_complet_equilibre_et_orthogonal(df):
    assert len(df) == 16
    assert (df.groupby(["E", "P", "T"]).size() == 2).all()
    X = df[["E", "P", "T"]].to_numpy()
    assert np.allclose(X.T @ X, 16 * np.eye(3))


def test_codage_angle():
    assert np.allclose(angle_vers_code([160, 172, 184]), [-1, 0, 1])
    assert np.allclose(code_vers_angle(angle_vers_code(178.3)), 178.3)


def test_effet_egal_difference_de_moyennes(df):
    m = ajuster(df, tous_les_termes())
    eff = m.tableau_effets().set_index("terme")["effet"]
    attendu = df[df.P == 1].distance_cm.mean() - df[df.P == -1].distance_cm.mean()
    assert eff["P"] == pytest.approx(attendu)


def test_modele_complet_residu_egal_erreur_pure(df):
    m = ajuster(df, tous_les_termes())
    sc_pe, ddl_pe = erreur_pure(df)
    assert m.sc_residuelle == pytest.approx(sc_pe)
    assert m.ddl_residuel == ddl_pe == 8


def test_reproduit_anova_du_cours(df):
    """Chiffres de l'analyse d'origine (logiciel JMP) retrouvés à l'identique."""
    tab = anova(ajuster(df, REDUIT), df).set_index("source")
    assert tab.loc["Modèle", "somme_carres"] == pytest.approx(89328.328, abs=1e-3)
    assert tab.loc["Erreur", "somme_carres"] == pytest.approx(442.40625)
    assert tab.loc["  dont défaut d'ajustement", "somme_carres"] == pytest.approx(228.78125)
    assert tab.loc["  dont erreur pure", "somme_carres"] == pytest.approx(213.625)
    assert tab.loc["Modèle", "F"] == pytest.approx(403.8294, abs=1e-3)
    assert tab.loc["  dont défaut d'ajustement", "p_value"] == pytest.approx(0.0544, abs=1e-4)


def test_angle_pour_cible(df):
    m = ajuster(df, REDUIT)
    angle = angle_pour_cible(m, 292.0)
    assert 160 <= angle <= 184
    assert m.predire(1, 1, angle_vers_code(angle))[0] == pytest.approx(292.0)
    with pytest.raises(ValueError):
        angle_pour_cible(m, 500.0)


def test_intervalle_prediction_contient_la_prediction(df):
    m = ajuster(df, REDUIT)
    yhat, bas, haut = m.intervalle_prediction(1, 1, 0.5, m=4)
    assert bas < yhat < haut
    _, bas1, haut1 = m.intervalle_prediction(1, 1, 0.5, m=1)
    assert haut1 - bas1 > haut - bas


def test_reproduit_logworth_du_cours(df):
    eff = ajuster(df, REDUIT).tableau_effets().set_index("terme")["logworth"]
    attendu = {"P": 10.317, "T": 10.172, "E": 7.533, "PT": 5.745, "ET": 2.495}
    for terme, lw in attendu.items():
        assert eff[terme] == pytest.approx(lw, abs=1e-3)
