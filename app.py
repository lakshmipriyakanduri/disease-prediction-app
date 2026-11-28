import joblib
import pandas as pd
import streamlit as st

art = joblib.load("model.joblib")
model = art["model"]
feats = art["features"]

st.set_page_config(page_title="Disease Prediction", page_icon="🩺")
st.title("Disease Prediction App")
st.caption("Educational demo. Not a medical diagnosis.")

imp_all = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
top = list(imp_all.index[:10])
st.subheader("Enter patient measurements")
vals = {}
cols = st.columns(2)
for i, f in enumerate(top):
    vals[f] = cols[i % 2].number_input(
        f,
        min_value=float(art["mins"][f]),
        max_value=float(art["maxs"][f]),
        value=float(art["means"][f]),
    )

if st.button("Predict"):
    row = {f: vals.get(f, art["means"][f]) for f in feats}
    X = pd.DataFrame([row])
    p = model.predict_proba(X)[0]
    label = model.predict(X)[0]
    if label == 1:
        st.success("Benign (low risk)")
    else:
        st.error("Malignant (high risk)")
    st.write("Confidence: " + str(round(max(p) * 100, 1)) + "%")
    imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False).head(8)
    st.subheader("Top features driving the model")
    st.bar_chart(imp)