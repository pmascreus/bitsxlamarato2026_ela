"""Visualització final (pacient i metge) dels resultats de codi.ipynb.

Cal haver executat codi.ipynb fins al final (genera net/models_m3.joblib i net/resultats_m4.joblib).
Executar amb:  streamlit run ballesteros_mas_app.py
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title='ELA · Previsió a 6 mesos', layout='wide')

NOMS = {'gastro': 'Gastrostomia', 'vni': 'Ventilació no invasiva', 'mort': 'Mort'}
COLORS = {'gastro': '#257de0', 'vni': '#f47230', 'mort': '#00b894'}
VARS_PACIENT = {'bulbar': 'Funció bulbar (0-12)', 'motor_fi': 'Motor fi (0-12)', 'motor_gros': 'Motor gros (0-12)',
                'respiratori': 'Respiratori (0-12)', 'fvc_pct': 'FVC (% normal)', 'Weight': 'Pes (kg)',
                'perdua_pes_pct': 'Pèrdua de pes (%)'}
MESOS = {0: 'Inici', 90: '3 mesos', 180: '6 mesos', 270: '9 mesos', 360: '12 mesos'}

plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#e6e6e6', 'axes.edgecolor': '#999999', 'font.size': 9})

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 0.5rem;}
.titol {text-align: center; margin: 0;}
.subtitol {text-align: center; color: #666666; margin: 0 0 0.4rem 0;}
.targeta {border-left: 6px solid; border-radius: 6px; background: #f7f7f7;
          padding: 0.55rem 0.9rem; margin-bottom: 0.6rem;}
.targeta .nom {color: #444444; font-size: 0.95rem;}
.targeta .pct {color: #191919; font-size: 2.1rem; font-weight: 700; line-height: 1.1;}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def carregar():
    return joblib.load('net/models_m3.joblib'), joblib.load('net/resultats_m4.joblib')


m3, m4 = carregar()
models, H0, DIES, FEATURES, EVENTS = m3['models'], m3['H0'], m3['DIES'], m3['FEATURES'], m3['EVENTS']
test = m4['test']


# Mateixa lògica que el càlcul de la CIF del notebook, però guardant la incidència acumulada dia a dia
def cif_corba(X):
    dm = xgb.DMatrix(X[FEATURES])
    H = np.stack([np.outer(models[n].predict(dm), H0[n]) for n in EVENTS])
    dH = np.diff(H, axis=2, prepend=0)
    dH_tot = dH.sum(0)
    S_prev = np.exp(-(H.sum(0) - dH_tot))
    p_dia = S_prev * (1 - np.exp(-dH_tot))
    return (p_dia * dH / np.where(dH_tot > 0, dH_tot, 1)).cumsum(axis=2)   # (3, pacients, dies)


@st.cache_data
def pacients_exemple():
    # 4 pacients del test seguits a tots els landmarks: el de més risc de cada esdeveniment i el de menys risc total
    n_lm = test.groupby('subject_id')['t_L'].nunique()
    t0 = test[(test['t_L'] == 0) & test['subject_id'].isin(n_lm[n_lm == n_lm.max()].index)].set_index('subject_id')
    triats = []
    for col in ['cif_gastro', 'cif_vni', 'cif_mort']:
        triats.append(t0.drop(triats)[col].idxmax())
    triats.append(t0.drop(triats)[['cif_gastro', 'cif_vni', 'cif_mort']].sum(axis=1).idxmin())
    return triats


st.markdown('<h2 class="titol">Què pot passar en els pròxims 6 mesos?</h2>'
            '<p class="subtitol">Probabilitat de gastrostomia, ventilació no invasiva i mort en persones amb ELA</p>',
            unsafe_allow_html=True)

tab_pac, tab_met = st.tabs(['👤 Pacient', '🩺 Metge'])

# =====================================================================  PACIENT
with tab_pac:
    ids = pacients_exemple()
    c1, c2 = st.columns(2)
    with c1:
        pid = st.segmented_control('Pacient', ids, default=ids[0], format_func=lambda i: f'Pacient {i}', key='pid')
    pid = pid if pid is not None else ids[0]
    files_p = test[test['subject_id'] == pid].sort_values('t_L')
    with c2:
        tLs = files_p['t_L'].tolist()
        tL = st.segmented_control('Moment del seguiment', tLs, default=tLs[0],
                                  format_func=lambda t: MESOS.get(t, f'dia {t}'), key=f'tL_{pid}')
    tL = tL if tL is not None else tLs[0]
    fila = files_p[files_p['t_L'] == tL]

    graf, pcts = st.columns([2.3, 1])
    with graf:
        corba = cif_corba(fila)[:, 0, :]
        fig, ax = plt.subplots(figsize=(8, 2.8))
        for i, nom in enumerate(EVENTS):
            ax.plot(DIES, corba[i] * 100, lw=2, c=COLORS[nom], label=NOMS[nom])
        ax.set(xlabel='dies a partir d\'ara', ylabel='probabilitat (%)', xlim=(0, DIES[-1]), ylim=(0, None),
               title='Probabilitat acumulada de cada esdeveniment')
        ax.legend(frameon=False, loc='upper left')
        fig.tight_layout()
        st.pyplot(fig, width='stretch')
    with pcts:
        st.markdown('**Probabilitat en els pròxims 6 mesos**')
        valors = sorted(((fila[f'cif_{n}'].iloc[0], n) for n in EVENTS), reverse=True)
        for p, n in valors:
            st.markdown(f'<div class="targeta" style="border-left-color:{COLORS[n]}">'
                        f'<div class="nom">{NOMS[n]}</div><div class="pct">{p * 100:.1f} %</div></div>',
                        unsafe_allow_html=True)

    evol = files_p.set_index('t_L')[[v for v in VARS_PACIENT if v in files_p]].rename(columns=VARS_PACIENT)
    evol.index = [MESOS.get(t, f'dia {t}') for t in evol.index]
    st.dataframe(evol.round(1).map(lambda v: '–' if pd.isna(v) else f'{v:g}'), width='stretch')

# =====================================================================  METGE
with tab_met:
    dm_test = xgb.DMatrix(test[FEATURES])
    cols = st.columns(3)
    for col, nom in zip(cols, EVENTS):
        shap = models[nom].predict(dm_test, pred_contribs=True)[:, :-1]
        imp = pd.Series(np.abs(shap).mean(0), index=FEATURES).nlargest(10)[::-1]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.barh(imp.index, imp.values, color=COLORS[nom])
        ax.grid(axis='y', visible=False)
        ax.set_axisbelow(True)
        ax.set(title=f'{NOMS[nom]}: variables més influents', xlabel='mitjana |SHAP| al test')
        fig.tight_layout()
        col.pyplot(fig, width='stretch')

    st.markdown('**Validació per subgrups al test** (mitjana de les mètriques calculades a cada moment de seguiment)')
    sub = m4['subgrups'].reindex(columns=pd.MultiIndex.from_product([['c_index', 'auc_180'], list(EVENTS)])).round(3).rename(columns=NOMS, level=1).rename(columns={'c_index': 'C-index', 'auc_180': 'AUC 6 mesos'}, level=0)
    st.dataframe(sub, width='stretch')
