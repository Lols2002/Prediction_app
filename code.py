"""Gaz -> électricité, France et Allemagne : construction des données, modèle et export pour l'app Streamlit.

Aligné sur app_gaz_electricite_autonome.py :
- la table journalière a exactement les colonnes de la table embarquée dans l'app ;
- les variables explicatives et les spécifications (base, charge résiduelle, sans demande) sont les mêmes ;
- les scores, le pass-through et la validation glissante sont calculés comme dans l'app.
Le script exporte aussi la table et la chaîne DONNEES_B64 à coller dans l'app.
"""
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=False) # gdown sert à lire le Drive de l'équipe
import base64, contextlib, gzip, io, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
warnings.filterwarnings('ignore')
pd.set_option('display.width', 200)

PAYS = ['FR', 'DE']
NOMS_PAYS = {'FR': 'France', 'DE': 'Allemagne'}
DRIVE_FOLDER = 'https://drive.google.com/drive/folders/16nvh-yV8rJAcqNb1qyTAtL_xpJGxf1pM'
FICHIERS_XLSX = ['european_wholesale_electricity_price_data_daily.xlsx', 'Gas_price_2015-2026.xlsx']
# Colonnes de la table journalière : identiques à la table embarquée dans l'app (DONNEES_B64)
COLONNES_APP = ['date', 'elec_FR', 'elec_DE', 'gaz', 'conso_FR', 'eolien_FR', 'solaire_FR', 'nucleaire_FR',
                'conso_DE', 'eolien_DE', 'solaire_DE', 'nucleaire_DE', 'conso_prevue_FR_J', 'eolien_FR_J',
                'solaire_FR_J', 'conso_prevue_DE_J', 'eolien_DE_J', 'solaire_DE_J']


#====================================================================================================
# 0. TÉLÉCHARGEMENTS
#====================================================================================================
def telecharger(url, params=None): # on réessaie plusieurs fois : ces sites coupent parfois la connexion
    for essai in range(6):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r
        except requests.exceptions.RequestException:
            pass
        time.sleep(3 + 3 * essai) # on attend un peu plus à chaque essai
    raise RuntimeError('Téléchargement impossible : ' + url)


def telecharger_prix(data_path):
    """Prix de l'élec (Ember) et du gaz (Argus) : les deux .xlsx du Drive de l'équipe."""
    if all((data_path / nom).exists() for nom in FICHIERS_XLSX):
        return
    import gdown
    print('Téléchargement des prix depuis le Drive...')
    for f in gdown.download_folder(DRIVE_FOLDER, skip_download=True, quiet=True):
        nom = Path(f.path).name
        if nom in FICHIERS_XLSX:
            gdown.download(id=f.id, output=str(data_path / nom), quiet=True)
            print('  téléchargé :', nom)


def telecharger_mix_fr(data_path):
    """Mix français (RTE éCO2mix) : moyenne journalière faite par le serveur (MW).
    consommation = réalisé ; prevision_j1 = prévision de consommation faite la veille."""
    fichier = data_path / 'mix_FR_eco2mix_v2.csv'
    if not fichier.exists():
        print('Téléchargement du mix français (éCO2mix)...')
        r = telecharger('https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-cons-def/exports/csv',
                        {'select': 'date, avg(consommation) as conso_FR, avg(prevision_j1) as conso_prevue_FR, '
                                   'avg(eolien) as eolien_FR, avg(solaire) as solaire_FR, avg(nucleaire) as nucleaire_FR',
                         'group_by': 'date', 'delimiter': ','})
        fichier.write_bytes(r.content)
    return fichier


def telecharger_mix_de(data_path):
    """Mix allemand (SMARD) : consommation, éolien, solaire, nucléaire (MWh par jour)."""
    fichier = data_path / 'mix_DE_smard.csv'
    if not fichier.exists():
        print('Téléchargement du mix allemand (SMARD, environ 1 minute)...')
        series = {'conso_DE': 411, 'eolien_terre': 123, 'eolien_mer': 3791, 'solaire_DE': 125, 'nucleaire_DE': 1224}
        mix_DE = {}
        for nom, numero in series.items():
            base_url = f'https://www.smard.de/app/chart_data/{numero}/DE/'
            points = []
            for debut in telecharger(base_url + 'index_day.json').json()['timestamps']: # un fichier par année
                points += telecharger(base_url + f'{numero}_DE_day_{debut}.json').json()['series']
            dates = pd.to_datetime([p[0] for p in points], unit='ms', utc=True).tz_convert('Europe/Berlin').tz_localize(None).normalize()
            mix_DE[nom] = pd.Series([p[1] for p in points], index=dates)
        mix_DE = pd.DataFrame(mix_DE)
        mix_DE.index.name = 'date'
        mix_DE.to_csv(fichier)
    return fichier


#====================================================================================================
# 1. CONSTRUCTION DE LA TABLE JOURNALIÈRE (mêmes colonnes que l'app)
#====================================================================================================
def construire_table(data_path, fichier_FR, fichier_DE):
    # Prix de l'électricité (Ember) et du gaz (TTF, Argus)
    elec = pd.read_excel(data_path / FICHIERS_XLSX[0])
    elec = elec[['Date', 'ISO3 Code', 'Price (EUR/MWhe)']]
    elec.columns = ['date', 'pays', 'prix']
    elec['pays'] = elec['pays'].str.strip()
    elec = elec[elec['pays'].isin(['FRA', 'DEU'])]
    elec = elec.pivot(index='date', columns='pays', values='prix')
    elec = elec.rename(columns={'FRA': 'elec_FR', 'DEU': 'elec_DE'})

    gaz = pd.read_excel(data_path / FICHIERS_XLSX[1], skiprows=1, usecols=[0, 1])
    gaz.columns = ['date', 'gaz']

    df = elec.join(gaz.set_index('date'), how='left') # on garde tous les jours de l'élec, week-ends compris
    df['gaz'] = df['gaz'].ffill() # week-end ou férié : prix du gaz du dernier jour connu
    df = df.loc['2015-01-05':] # 1er-4 janvier 2015 : prix de l'élec figés -> supprimés
    df['elec_FR'] = df['elec_FR'].interpolate() # 28/02/2026 absent en France

    # Mix en GW moyens sur la journée
    fr = pd.read_csv(fichier_FR, encoding='utf-8-sig', parse_dates=['date']).set_index('date') / 1000
    de = pd.read_csv(fichier_DE, parse_dates=['date']).set_index('date') / 24000
    de['eolien_DE'] = de['eolien_terre'] + de['eolien_mer'].fillna(0)
    de['nucleaire_DE'] = de['nucleaire_DE'].fillna(0) # plus de nucléaire depuis le 15 avril 2023 : 0 GW
    df = (df.join(fr[['conso_FR', 'conso_prevue_FR', 'eolien_FR', 'solaire_FR', 'nucleaire_FR']])
            .join(de[['conso_DE', 'eolien_DE', 'solaire_DE', 'nucleaire_DE']]))

    # Colonnes « J » : ce qui est connu le jour J avant l'enchère de J-1
    df['conso_prevue_FR_J'] = df['conso_prevue_FR']   # prévision de consommation faite la veille
    df['eolien_FR_J'] = df['eolien_FR']               # TODO : prévision éolien/solaire J-1 (ENTSO-E) si disponible
    df['solaire_FR_J'] = df['solaire_FR']             #        sinon valeur réalisée (approximation)
    df['conso_prevue_DE_J'] = df['conso_DE']          # Allemagne : valeurs du jour, comme dans la table de l'app
    df['eolien_DE_J'] = df['eolien_DE']
    df['solaire_DE_J'] = df['solaire_DE']
    return df


#====================================================================================================
# 2. VARIABLES EXPLICATIVES (mêmes décalages que l'app)
#====================================================================================================
def ajouter_variables(df):
    df = df.copy()
    for p in PAYS:
        for k in [1, 7]: # élec J-1 et J-7 : prix fixés lors des enchères précédentes
            df[f'elec{p}_J{k}'] = df[f'elec_{p}'].shift(k)
        df[f'nucleaire_{p}_J2'] = df[f'nucleaire_{p}'].shift(2) # nucléaire de J-2, connu avant l'enchère
        df[f'charge_{p}_J'] = df[f'conso_prevue_{p}_J'] - df[f'eolien_{p}_J'] - df[f'solaire_{p}_J']
    for k in [2, 7]: # gaz J-1 clôture après l'enchère -> J-2
        df[f'gaz_J{k}'] = df['gaz'].shift(k)
    df['an_cos'] = np.cos(2 * np.pi * df.index.dayofyear / 365.25) # la saison sur un cercle
    df['an_sin'] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    df['sem_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7) # lundi = 0, dimanche collé au lundi
    df['sem_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    return df


def specs_pour(p):
    """Spécifications du modèle, identiques à l'app."""
    lags = [f'elec{p}_J1', f'elec{p}_J7']
    gaz_vars = ['gaz_J2', 'gaz_J7']
    calendrier = ['an_cos', 'an_sin', 'sem_cos', 'sem_sin']
    nuc = [f'nucleaire_{p}_J2']
    if p == 'FR':
        return {
            'base': lags + gaz_vars + calendrier + ['conso_prevue_FR_J', 'eolien_FR_J', 'solaire_FR_J'] + nuc,
            'charge résiduelle': lags + gaz_vars + calendrier + ['charge_FR_J'] + nuc,
        }
    return {
        'sans demande': lags + gaz_vars + calendrier + ['eolien_DE_J', 'solaire_DE_J'] + nuc,
        'base': lags + gaz_vars + calendrier + ['conso_prevue_DE_J', 'eolien_DE_J', 'solaire_DE_J'] + nuc,
        'charge résiduelle': lags + gaz_vars + calendrier + ['charge_DE_J'] + nuc,
    }


def donnees(df, p, specs):
    """Jours où toutes les variables de toutes les spécifications sont connues."""
    y = f'elec_{p}'
    toutes = sorted(set(sum(specs.values(), [])) | {y})
    return df.dropna(subset=toutes).copy()


#====================================================================================================
# 3. ÉVALUATION (mêmes mesures que l'app)
#====================================================================================================
def scores(y_vrai, y_pred):
    return {'R2': round(r2_score(y_vrai, y_pred), 2),
            'MAE': round(mean_absolute_error(y_vrai, y_pred), 1), # erreur moyenne en €/MWh
            'RMSE': round(float(np.sqrt(mean_squared_error(y_vrai, y_pred))), 1)} # punit plus les grosses erreurs


def modele(df, p, nom):
    """Modèle final : entraîné sur 2015-2023, comme dans l'app."""
    specs = specs_pour(p)
    v = specs[nom]
    data = donnees(df, p, specs)
    train = data.loc[:'2023-12-31']
    return LinearRegression().fit(train[v], train[f'elec_{p}']), v


def validation_glissante(df, p):
    """Une année de test à la fois (2019-2025), entraînement sur les années précédentes."""
    specs = specs_pour(p)
    data = donnees(df, p, specs)
    y = f'elec_{p}'
    lignes = []
    for annee in range(2019, 2026):
        tr = data.loc[:f'{annee - 1}-12-31']
        te = data.loc[f'{annee}-01-01':f'{annee}-12-31']
        for nom, v in specs.items():
            m = LinearRegression().fit(tr[v], tr[y])
            pr = m.predict(te[v])
            lignes.append({'année': annee, 'modèle': nom,
                           'MAE': mean_absolute_error(te[y], pr), 'R2': r2_score(te[y], pr)})
    return pd.DataFrame(lignes)


def bilan_test(df, p):
    """Coefficients, pass-through et scores sur 2024-2026, pour chaque spécification."""
    specs = specs_pour(p)
    data = donnees(df, p, specs)
    y = f'elec_{p}'
    test = data.loc['2024-01-01':]
    out = {}
    for nom in specs:
        m, v = modele(df, p, nom)
        coefs = pd.Series(m.coef_, index=v)
        somme_elec = coefs[[c for c in v if c.startswith(f'elec{p}_')]].sum()
        somme_gaz = coefs[[c for c in v if c.startswith('gaz_')]].sum()
        passthrough = somme_gaz / (1 - somme_elec) if 1 - somme_elec > 0.05 else np.nan
        pr = m.predict(test[v])
        out[nom] = {'coefs': coefs, 'intercept': m.intercept_, 'passthrough': passthrough,
                    'MAE': mean_absolute_error(test[y], pr), 'R2': r2_score(test[y], pr),
                    'RMSE': float(np.sqrt(mean_squared_error(test[y], pr)))}
    naive = df.dropna(subset=[y, f'elec{p}_J1', f'elec{p}_J7']).loc['2024-01-01':]
    out['_naif'] = {'prix_moyen': naive[y].mean(),
                    'MAE_hier': mean_absolute_error(naive[y], naive[f'elec{p}_J1']),
                    'MAE_J7': mean_absolute_error(naive[y], naive[f'elec{p}_J7'])}
    return out


#====================================================================================================
# 4. EXPORT POUR L'APP
#====================================================================================================
def exporter_pour_app(df, chemin_csv, chemin_b64):
    """Écrit la table au format de l'app, et la chaîne DONNEES_B64 à coller dans l'app."""
    table = df.loc['2015-01-05':, COLONNES_APP[1:]].round(3)
    table.index.name = 'date'
    table.to_csv(chemin_csv, date_format='%Y-%m-%d')
    texte = table.to_csv(date_format='%Y-%m-%d')
    b64 = base64.b64encode(gzip.compress(texte.encode('utf-8'))).decode('ascii')
    lignes = [b64[i:i + 100] for i in range(0, len(b64), 100)]
    Path(chemin_b64).write_text('DONNEES_B64 = (\n' + '\n'.join(f'    "{l}"' for l in lignes) + '\n)\n', encoding='utf-8')
    print(f'Table exportée : {chemin_csv} ({len(table)} jours), chaîne pour l\'app : {chemin_b64}')


#====================================================================================================
# 5. PROGRAMME PRINCIPAL
#====================================================================================================
def main():
    data_path = Path('/content/data') if Path('/content').exists() else Path.cwd() / 'data'
    data_path.mkdir(parents=True, exist_ok=True)
    print('Données dans', data_path)

    telecharger_prix(data_path)
    fichier_FR = telecharger_mix_fr(data_path)
    fichier_DE = telecharger_mix_de(data_path)

    df = ajouter_variables(construire_table(data_path, fichier_FR, fichier_DE))
    exporter_pour_app(df, data_path / 'table_app.csv', data_path / 'donnees_app_b64.txt')

    finaux = {}
    for p in PAYS:
        nom_pays = NOMS_PAYS[p]
        data = donnees(df, p, specs_pour(p))
        train, test = data.loc[:'2023-12-31'], data.loc['2024-01-01':]
        print(f'\n################ {nom_pays} : {len(train)} jours de train, {len(test)} jours de test ################')

        # Références naïves : un modèle utile doit faire mieux qu'elles
        print('Naïf "prix de la veille"         :', scores(test[f'elec_{p}'], test[f'elec{p}_J1']))
        print('Naïf "même jour semaine d\'avant" :', scores(test[f'elec_{p}'], test[f'elec{p}_J7']))

        bilan = bilan_test(df, p)
        naif = bilan.pop('_naif')
        for nom, b in bilan.items():
            print(f'\n[{nom}]')
            print(f"élec(J) = {b['intercept']:.2f}")
            for v, a in b['coefs'].items():
                print(f"        {'-' if a < 0 else '+'} {abs(a):.3f} × {v}")
            print('pass-through long terme =', 'non fiable' if pd.isna(b['passthrough']) else f"{b['passthrough']:.2f}")
            print({k: round(b[k], 2) for k in ['MAE', 'R2', 'RMSE']})
        print(f"\nPrix moyen sur le test : {naif['prix_moyen']:.1f} €/MWh | MAE hier {naif['MAE_hier']:.1f} | MAE J-7 {naif['MAE_J7']:.1f}")

        print('\nValidation glissante, MAE par année testée (€/MWh) :')
        print(validation_glissante(df, p).pivot(index='année', columns='modèle', values='MAE').round(1))

        # Ré-apprentissage chaque mois sur le test (spécification « base »)
        v = specs_pour(p)['base']
        prev = []
        for mois in pd.period_range('2024-01', test.index.max().to_period('M'), freq='M'):
            b = test.loc[str(mois)]
            if len(b):
                avant = data.loc[:mois.start_time - pd.Timedelta(days=1)]
                mm = LinearRegression().fit(avant[v], avant[f'elec_{p}'])
                prev.append(pd.Series(mm.predict(b[v]), index=b.index))
        prev = pd.concat(prev)
        print('Ré-apprentissage chaque mois (base), test 2024-2026 :', scores(test.loc[prev.index, f'elec_{p}'], prev))

        m, v = modele(df, p, 'base')
        finaux[p] = (m, v, test)

    # Vrai prix et prévision sur le test
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for ax, p in zip(axes, PAYS):
        m, v, test = finaux[p]
        ax.plot(test.index, test[f'elec_{p}'], c='grey', lw=0.8, label='vrai prix')
        ax.plot(test.index, m.predict(test[v]), lw=1, label='prévision (base)')
        ax.set_ylabel('€/MWh')
        ax.set_title(f'{NOMS_PAYS[p]} : test 2024-2026')
        ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    return df


# Point d'entrée Streamlit : le calcul tourne quand on clique, et sa sortie texte s'affiche dans la page
st.set_page_config(page_title='Gaz -> électricité : préparation', layout='wide')
st.title('Gaz et électricité : données et modèle')
if st.button('Lancer le calcul'):
    sortie = io.StringIO()
    with st.spinner('Téléchargements et calculs en cours (plusieurs minutes la première fois)...'):
        with contextlib.redirect_stdout(sortie):
            main()
    st.code(sortie.getvalue())
