"""Analyse du plan d'expérience catapulte et écriture des résultats dans results/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.doe import (
    FACTEURS,
    ajuster,
    angle_pour_cible,
    angle_vers_code,
    anova,
    charger_confirmation,
    charger_essais,
    tous_les_termes,
)

OUT = Path(__file__).parent / "results"
CIBLE = 292.0
TERMES_REDUITS = ["E", "P", "T", "ET", "PT"]  # modèle retenu dans la version du cours


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = charger_essais()
    tirs = charger_confirmation()

    # 1. Modèle complet (7 effets) estimé sur les 16 essais, erreur = erreur pure (8 ddl)
    complet = ajuster(df, tous_les_termes())
    eff_c = complet.tableau_effets().sort_values("t", key=np.abs, ascending=False)
    eff_c.round(5).to_csv(OUT / "effets_modele_complet.csv", index=False)

    # 2. Modèle réduit (5 termes) : reproduction de l'analyse d'origine
    reduit = ajuster(df, TERMES_REDUITS)
    eff_r = reduit.tableau_effets().sort_values("t", key=np.abs, ascending=False)
    eff_r.round(5).to_csv(OUT / "effets_modele_reduit.csv", index=False)
    tab_anova = anova(reduit, df)
    tab_anova.round(5).to_csv(OUT / "anova_modele_reduit.csv", index=False)

    # 3. Dérive entre le premier et le second tir d'un même réglage
    paires = df.sort_values("essai").groupby(list(FACTEURS))["distance_cm"].agg(list)
    ecarts = np.array([b - a for a, b in paires])
    t_derive = stats.ttest_1samp(ecarts, 0.0)

    # 4. Réglage pour atteindre 292 cm et comparaison avec les tirs de confirmation
    lignes = []
    for nom, mod in [("réduit (5 termes)", reduit), ("complet (7 termes)", complet)]:
        angle = angle_pour_cible(mod, CIBLE, E=1, P=1)
        x = float(angle_vers_code(angle))
        yhat, bas, haut = mod.intervalle_prediction(1, 1, x, m=len(tirs))
        lignes.append({"modele": nom, "attache_elastique": "A", "pivot": 1,
                       "angle_deg": round(angle, 2), "prediction_cm": round(yhat, 2),
                       "ip95_moyenne_4_tirs_bas": round(bas, 2), "ip95_moyenne_4_tirs_haut": round(haut, 2),
                       "moyenne_tirs_confirmation": round(tirs.mean(), 2),
                       "dans_intervalle": bool(bas <= tirs.mean() <= haut)})
    cible = pd.DataFrame(lignes)
    cible.to_csv(OUT / "prediction_cible.csv", index=False)
    t_conf = stats.ttest_1samp(tirs, CIBLE)

    # Résumé console
    pd.set_option("display.width", 160)
    print("Modèle complet, effets (erreur pure, 8 ddl) :")
    print(eff_c[["libelle", "effet", "t", "p_value"]].round(4).to_string(index=False))
    print(f"\nModèle réduit : R² = {reduit.r2:.4f}, R² ajusté = {reduit.r2_ajuste:.4f},"
          f" écart type résiduel = {np.sqrt(reduit.cm_residuel):.2f} cm")
    print(tab_anova.round(4).to_string(index=False))
    print(f"\nModèle complet : R² = {complet.r2:.4f}, écart type de répétition = {np.sqrt(complet.cm_residuel):.2f} cm")
    print(f"\nDérive 2e tir moins 1er tir : moyenne {ecarts.mean():+.2f} cm, p = {t_derive.pvalue:.3f}")
    print("\nCible 292 cm :")
    print(cible.to_string(index=False))
    print(f"Tirs de confirmation : moyenne {tirs.mean():.2f} cm, écart type {tirs.std(ddof=1):.2f},"
          f" test contre 292 : p = {t_conf.pvalue:.3f}")

    figure(df, eff_c, complet, reduit, tirs, cible)


def figure(df, eff_c, complet, reduit, tirs, cible) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # Pareto des effets standardisés
    a = axes[0, 0]
    e = eff_c.iloc[::-1]
    seuil = stats.t.ppf(0.975, complet.ddl_residuel)
    couleurs = ["#2B6CB0" if abs(t) > seuil else "#A0AEC0" for t in e["t"]]
    a.barh(e["libelle"], np.abs(e["t"]), color=couleurs)
    a.axvline(seuil, color="#C53030", ls="--", lw=1.2)
    a.text(seuil + 0.5, len(e) - 0.45, f"seuil 5 % (|t| = {seuil:.2f})", color="#C53030", fontsize=9, va="center")
    for i, (t, ef) in enumerate(zip(e["t"], e["effet"])):
        a.text(abs(t) + 0.5, i, f"effet {ef:+.1f} cm", va="center", fontsize=8.5)
    a.set_xlim(0, np.abs(e["t"]).max() * 1.35)
    a.set_ylim(-0.6, len(e) - 0.1)
    a.set_xlabel("|t| de l'effet (modèle complet, erreur pure à 8 ddl)")
    a.set_title("Diagramme de Pareto des effets")

    # Interactions avec l'angle
    for a, f, lib, labels in [
        (axes[0, 1], "P", "Pivot", {1: "position 1 (haute)", -1: "position 2"}),
        (axes[1, 0], "E", "Attache élastique", {1: "A (haute)", -1: "B"}),
    ]:
        for niv, col in [(1, "#2B6CB0"), (-1, "#DD6B20")]:
            sous = df[df[f] == niv]
            m = sous.groupby("angle_deg")["distance_cm"].mean()
            a.plot(m.index, m.values, "o-", color=col, lw=2, label=f"{lib} {labels[niv]}")
            a.scatter(sous["angle_deg"], sous["distance_cm"], color=col, alpha=0.35, s=18)
        a.set_xlabel("Angle de départ (degrés)")
        a.set_ylabel("Distance (cm)")
        a.set_xticks([160, 184])
        a.grid(alpha=0.3)
        a.legend(frameon=False, loc="upper left")
    axes[0, 1].set_title("Interaction angle × pivot (moyenne sur l'élastique)")
    axes[1, 0].set_title("Interaction angle × élastique (moyenne sur le pivot)")

    # Observé contre prédit et tirs de confirmation
    a = axes[1, 1]
    a.scatter(reduit.ajuste, reduit.y, color="#2B6CB0", s=30, label="16 essais (modèle réduit)")
    lim = [60, 345]
    a.plot(lim, lim, color="#718096", lw=1)
    r = cible.iloc[0]
    a.scatter([r["prediction_cm"]] * len(tirs), tirs, color="#C53030", marker="x", s=40,
              label=f"4 tirs de confirmation (cible {CIBLE:.0f} cm)")
    # Encart : tirs de confirmation et intervalle de prédiction
    ins = a.inset_axes([0.55, 0.12, 0.42, 0.36])
    ins.axhspan(r["ip95_moyenne_4_tirs_bas"], r["ip95_moyenne_4_tirs_haut"], color="#FEB2B2", alpha=0.5,
                label="IP 95 % moyenne de 4 tirs")
    ins.axhline(CIBLE, color="#C53030", lw=1.2, label=f"cible {CIBLE:.0f} cm")
    ins.scatter(np.arange(1, len(tirs) + 1), tirs, color="#C53030", marker="x", s=40)
    ins.axhline(tirs.mean(), color="#2D3748", ls=":", lw=1.2, label=f"moyenne {tirs.mean():.1f} cm")
    ins.set_xticks(range(1, len(tirs) + 1))
    ins.set_xlim(0.5, len(tirs) + 0.5)
    ins.set_ylim(262, 306)
    ins.tick_params(labelsize=8)
    ins.set_title(f"Confirmation (A, pivot 1, {r['angle_deg']:.1f}°)", fontsize=8.5)
    ins.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=1)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("Distance prédite (cm)")
    a.set_ylabel("Distance observée (cm)")
    a.set_title(f"Observé contre prédit (R² = {reduit.r2:.3f})")
    a.grid(alpha=0.3)
    a.legend(frameon=False, loc="upper left")

    fig.suptitle("Plan factoriel complet 2³ répété : distance de tir de la catapulte", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "analyse_catapulte.png", dpi=150)


if __name__ == "__main__":
    main()
