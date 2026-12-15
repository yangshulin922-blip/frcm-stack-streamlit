"""Streamlit interface for the archived development-fitted stacking model."""
from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from predictor import predict_peak_load

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='FRCM–Concrete Peak Load Prediction',layout='wide')
st.markdown('''<style>
html,body,p,h1,h2,h3,label,input,button,[data-testid="stMarkdownContainer"],
[data-testid="stNumberInput"] *,[data-testid="stCaptionContainer"] * {
 font-family:"Times New Roman",Times,serif !important;
}
.main .block-container,[data-testid="stMainBlockContainer"] {max-width:1280px;padding:3rem 2rem 1rem;}
h1 {font-size:2.25rem !important;color:#203d52;}
h3 {font-size:1.5rem !important;color:#203d52;}
.parameter-label {font-size:22px !important;line-height:1.2;color:#203d52;font-weight:600;margin-bottom:8px;}
.parameter-label sub {font-size:.75em;}
.input-range {font-size:18px !important;line-height:1.2;color:#425563;padding-bottom:10px;}
.stNumberInput input,[data-testid="stNumberInput"] input {
 font-size:24px !important;line-height:1.25 !important;color:#163b50 !important;
 background:#f6f8fa;font-variant-numeric:tabular-nums;
}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *,
[data-testid="stCaption"],[data-testid="stCaption"] *,.stCaption,.stCaption * {
 font-size:18px !important;line-height:1.2 !important;color:#425563 !important;
}
div[data-testid="stVerticalBlock"] {gap:.65rem;}
.stButton button {background:#28526b;color:white;border:0;border-radius:5px;font-size:22px !important;}
.stButton button p {font-size:22px !important;}
.prediction {padding:14px 22px;background:#edf5f4;border-left:5px solid #438580;margin:12px 0;}
.prediction strong {font-size:2.5rem;color:#234f50;}
.prediction span {font-size:20px;}
.subtitle {color:#425563;font-size:18px;margin-bottom:8px;}
footer {visibility:hidden;}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    pack=joblib.load(ROOT/'stack_467.joblib')
    limits=pd.read_csv(ROOT/'applicability_ranges.csv').set_index('feature')
    return pack,pack['features'],limits

st.title('FRCM–Concrete Peak Load Prediction')
st.markdown('<div class="subtitle">Stacking ensemble · DT / ANN / CatBoost</div>',unsafe_allow_html=True)
try:
    model,features,limits=load_artifacts()
except Exception:
    st.error('The fitted model could not be loaded. Check the deployment files and package versions.')
    st.stop()

# Plain-text symbols keep all letters in Times New Roman without relying on
# visually similar Unicode glyphs or a separate equation font.
labels={
 'bc':'Concrete substrate width bc (mm)', 'fck':'Concrete compressive strength fck (MPa)',
 'tf':'Composite layer thickness tf (mm)', 'bf':'Bonded width bf (mm)',
 'Lf':'Bonded length Lf (mm)', 'ff':'Reinforcement tensile strength ff (MPa)',
 'Ef':'Reinforcement elastic modulus Ef (GPa)', 'fc':'Matrix compressive strength fc (MPa)',
 'ft':'Matrix tensile strength ft (MPa)', 'εtu(‰)':'Matrix ultimate tensile strain εtu (‰)',
 'Af':'Longitudinal reinforcement area Af (mm²)'}
symbols={'bc':('b','c','mm'),'fck':('f','ck','MPa'),'tf':('t','f','mm'),'bf':('b','f','mm'),'Lf':('L','f','mm'),'ff':('f','f','MPa'),'Ef':('E','f','GPa'),'fc':('f','c','MPa'),'ft':('f','t','MPa'),'εtu(‰)':('ε','tu','‰'),'Af':('A','f','mm²')}
st.subheader('Input parameters')
values={}
columns=st.columns(2,gap='large')
for col,keys in zip(columns,[features[:6],features[6:]]):
    with col:
        for name in keys:
            row=limits.loc[name]
            base,sub,unit=symbols[name]
            description=labels[name].rsplit(' ',2)[0]
            st.markdown(f'<div class="parameter-label">{description} <i>{base}</i><sub>{sub}</sub> ({unit})</div>',unsafe_allow_html=True)
            values[name]=st.number_input(labels[name],label_visibility='collapsed',
                min_value=float(row.development_min),max_value=float(row.development_max),
                value=float(row.development_median),format='%.3f',key=name,
                help=f'Development range: {row.development_min:g}–{row.development_max:g}.')
            st.markdown(f'<div class="input-range">Input range: {row.development_min:g}–{row.development_max:g} {unit}</div>',unsafe_allow_html=True)

submitted=st.button('Predict peak load',use_container_width=True)
if submitted:
    xx=np.array([[values[k] for k in features]],dtype=float)
    if not np.isfinite(xx).all():
        st.error('Enter finite numerical values for all eleven descriptors.')
    else:
        pred=float(predict_peak_load(model, xx)[0])
        if not np.isfinite(pred) or pred<0:
            st.error('The model returned a nonphysical prediction for this input combination.')
        else:
            st.markdown(f'<div class="prediction"><span>Predicted peak tensile force per bonded strip</span><br><strong>{pred:.2f} kN</strong></div>',unsafe_allow_html=True)

st.caption('Input bounds follow the development-set ranges. A_f denotes the cross-sectional area of the longitudinal reinforcement. The bounds describe individual inputs. Use combinations representative of the tested systems.')
st.caption('Research prediction interface · 467 test records · Model fitted on 326 training records · Performance and applicability are reported in the accompanying manuscript.')
with st.expander('Model provenance'):
    st.write('Fixed three-learner ensemble with sample-specific adaptive weights.')
    st.code(hashlib.sha256((ROOT/'stack_467.joblib').read_bytes()).hexdigest(),language=None)
