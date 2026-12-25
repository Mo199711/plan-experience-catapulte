"""Analyse d'un plan factoriel complet 2^k répété (moindres carrés, ANOVA, prédiction).

Codage des facteurs en -1 / +1 :
    E : point d'attache de l'élastique  (A, position haute = +1 ; B = -1)
    P : point pivot                      (1, position haute = +1 ; 2 = -1)
    T : angle de départ                  (184 degrés = +1 ; 160 degrés = -1)
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).resolve().parent.parent / "data"

FACTEURS = ("E", "P", "T")
NOMS = {
    "E": "Attache élastique",
    "P": "Point pivot",
    "T": "Angle de départ",
}
ANGLE_BAS, ANGLE_HAUT = 160.0, 184.0


def nom_terme(terme: str) -> str:
    return " × ".join(NOMS[f] for f in terme)


def charger_essais(chemin: Path | None = None) -> pd.DataFrame:
    """Lit les 16 essais et ajoute les facteurs codés E, P, T."""
    df = pd.read_csv(chemin or DATA / "essais.csv")
    df["E"] = np.where(df["attache_elastique"] == "A", 1, -1)
    df["P"] = np.where(df["pivot"] == 1, 1, -1)
    df["T"] = angle_vers_code(df["angle_deg"]).astype(int)
    return df


def charger_confirmation(chemin: Path | None = None) -> pd.Series:
    return pd.read_csv(chemin or DATA / "confirmation.csv")["distance_cm"]


def angle_vers_code(angle):
    centre = (ANGLE_HAUT + ANGLE_BAS) / 2
    demi = (ANGLE_HAUT - ANGLE_BAS) / 2
    return (np.asarray(angle, dtype=float) - centre) / demi


def code_vers_angle(x):
    centre = (ANGLE_HAUT + ANGLE_BAS) / 2
    demi = (ANGLE_HAUT - ANGLE_BAS) / 2
    return centre + demi * np.asarray(x, dtype=float)


def tous_les_termes(facteurs=FACTEURS) -> list[str]:
    """Effets principaux et toutes les interactions : E, P, T, EP, ET, PT, EPT."""
    return ["".join(c) for k in range(1, len(facteurs) + 1) for c in combinations(facteurs, k)]


def matrice(df: pd.DataFrame, termes: list[str]) -> np.ndarray:
    colonnes = [np.ones(len(df))]
    for t in termes:
        colonnes.append(np.prod([df[f].to_numpy(dtype=float) for f in t], axis=0))
    return np.column_stack(colonnes)


@dataclass
class Modele:
    termes: list[str]
    coef: np.ndarray          # constante puis un coefficient par terme
    se: np.ndarray
    sc_residuelle: float
    ddl_residuel: int
    sc_totale: float
    y: np.ndarray
    ajuste: np.ndarray
    x_inv: np.ndarray         # (X'X)^-1, pour les intervalles de prédiction

    @property
    def cm_residuel(self) -> float:
        return self.sc_residuelle / self.ddl_residuel

    @property
    def r2(self) -> float:
        return 1 - self.sc_residuelle / self.sc_totale

    @property
    def r2_ajuste(self) -> float:
        n, p = len(self.y), len(self.coef)
        return 1 - (self.sc_residuelle / (n - p)) / (self.sc_totale / (n - 1))

    def tableau_effets(self) -> pd.DataFrame:
        t = self.coef[1:] / self.se[1:]
        p = 2 * stats.t.sf(np.abs(t), self.ddl_residuel)
        return pd.DataFrame(
            {
                "terme": self.termes,
                "libelle": [nom_terme(x) for x in self.termes],
                "coefficient": self.coef[1:],
                "effet": 2 * self.coef[1:],
                "erreur_type": self.se[1:],
                "t": t,
                "p_value": p,
                "logworth": -np.log10(p),
            }
        )

    def predire(self, E, P, T) -> np.ndarray:
        df = pd.DataFrame({"E": np.atleast_1d(E), "P": np.atleast_1d(P), "T": np.atleast_1d(T)})
        return matrice(df, self.termes) @ self.coef

    def intervalle_prediction(self, E, P, T, m: int = 1, niveau: float = 0.95):
        """Intervalle pour la moyenne de m nouveaux tirs au point (E, P, T)."""
        df = pd.DataFrame({"E": [E], "P": [P], "T": [T]})
        x0 = matrice(df, self.termes)[0]
        yhat = float(x0 @ self.coef)
        var = self.cm_residuel * (1 / m + x0 @ self.x_inv @ x0)
        q = stats.t.ppf(0.5 + niveau / 2, self.ddl_residuel)
        return yhat, yhat - q * np.sqrt(var), yhat + q * np.sqrt(var)


def ajuster(df: pd.DataFrame, termes: list[str], reponse: str = "distance_cm") -> Modele:
    X = matrice(df, termes)
    y = df[reponse].to_numpy(dtype=float)
    x_inv = np.linalg.inv(X.T @ X)
    coef = x_inv @ X.T @ y
    ajuste = X @ coef
    scr = float(((y - ajuste) ** 2).sum())
    ddl = len(y) - X.shape[1]
    se = np.sqrt(np.diag(x_inv) * scr / ddl)
    sct = float(((y - y.mean()) ** 2).sum())
    return Modele(list(termes), coef, se, scr, ddl, sct, y, ajuste, x_inv)


def erreur_pure(df: pd.DataFrame, reponse: str = "distance_cm") -> tuple[float, int]:
    """Somme des carrés entre répétitions d'un même réglage, et ses degrés de liberté."""
    g = df.groupby(list(FACTEURS))[reponse]
    sc = float(g.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    ddl = int((g.size() - 1).sum())
    return sc, ddl


def anova(modele: Modele, df: pd.DataFrame) -> pd.DataFrame:
    """ANOVA du modèle et décomposition de l'erreur en défaut d'ajustement et erreur pure."""
    p = len(modele.coef) - 1
    sc_mod = modele.sc_totale - modele.sc_residuelle
    sc_pe, ddl_pe = erreur_pure(df)
    sc_lof = modele.sc_residuelle - sc_pe
    ddl_lof = modele.ddl_residuel - ddl_pe
    lignes = [
        ("Modèle", p, sc_mod, sc_mod / p, (sc_mod / p) / modele.cm_residuel,
         stats.f.sf((sc_mod / p) / modele.cm_residuel, p, modele.ddl_residuel)),
        ("Erreur", modele.ddl_residuel, modele.sc_residuelle, modele.cm_residuel, np.nan, np.nan),
    ]
    if ddl_lof > 0:
        f_lof = (sc_lof / ddl_lof) / (sc_pe / ddl_pe)
        lignes += [
            ("  dont défaut d'ajustement", ddl_lof, sc_lof, sc_lof / ddl_lof, f_lof,
             stats.f.sf(f_lof, ddl_lof, ddl_pe)),
            ("  dont erreur pure", ddl_pe, sc_pe, sc_pe / ddl_pe, np.nan, np.nan),
        ]
    lignes.append(("Total corrigé", len(modele.y) - 1, modele.sc_totale, np.nan, np.nan, np.nan))
    return pd.DataFrame(lignes, columns=["source", "ddl", "somme_carres", "carre_moyen", "F", "p_value"])


def angle_pour_cible(modele: Modele, cible: float, E: int = 1, P: int = 1) -> float:
    """Angle (en degrés) qui donne la distance cible, le modèle étant linéaire en T."""
    a0 = float(modele.predire(E, P, 0)[0])
    a1 = float(modele.predire(E, P, 1)[0]) - a0
    x = (cible - a0) / a1
    if not -1 <= x <= 1:
        raise ValueError("La cible est hors du domaine expérimental pour ce réglage.")
    return float(code_vers_angle(x))
