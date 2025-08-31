import streamlit as st
import numpy as np
import cv2
import os
import pandas as pd
import matplotlib.pyplot as plt
from cellpose import models
import trackpy as tp
import tempfile
from skimage.measure import regionprops, label

# ---------------------
# Interface utilisateur
# ---------------------
st.title("Pipeline de suivi cellulaire")
st.write("""
Étapes : 
1. Upload → 2. Sélection du modèle → 3. Prétraitement → 4. Segmentation → 
5. Extraction centroïdes → 6. Tracking → 7. Visualisation & Export
""")

# ---------------------
# Upload des images
# ---------------------
uploaded_files = st.file_uploader(
    "Chargez une séquence d'images (png/tif) issues de la microscopie", 
    accept_multiple_files=True, 
    type=["png", "tif"]
)

# ---------------------
# Sélection du modèle Cellpose
# ---------------------
model_choice = st.selectbox(
    "Choisir le modèle Cellpose", 
    ["cpsam (défaut)", "cyto3", "nuclei", "tissuenet", "livecell"]
)

# ---------------------
# Bouton pour lancer le traitement
# ---------------------
if uploaded_files and st.button("Lancer segmentation et tracking"):
    # Création dossier temporaire
    tmp_dir = tempfile.mkdtemp()
    images = []

    st.info("Prétraitement des images (grayscale, redimension, normalisation)...")
    for i, file in enumerate(sorted(uploaded_files, key=lambda x: x.name)):
        file_path = os.path.join(tmp_dir, file.name)
        with open(file_path, "wb") as f:
            f.write(file.getbuffer())

        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            st.warning(f"Impossible de lire le fichier {file.name}, il sera ignoré.")
            continue

        # Prétraitement : resize + normalisation
        img = cv2.resize(img, (256, 256))
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        images.append(img)

    if len(images) == 0:
        st.error("Aucune image valide à traiter.")
    else:
        images = np.array(images)
        st.success(f"{len(images)} images chargées et prétraitées.")

        # ---------------------
        # Segmentation Cellpose
        # ---------------------
        st.write("### Étape 1 : Segmentation Cellpose")
        st.info("Chargement du modèle Cellpose...")
        if model_choice == "cpsam (défaut)":
            model = models.CellposeModel(gpu=False)
        else:
            model = models.CellposeModel(pretrained_model=model_choice)

        masks_all = []
        centroids = []

        st.info("Segmentation en cours...")
        progress_bar = st.progress(0)  # barre de progression initialisée
        status_text = st.empty()       # texte pour indiquer l'image en cours

        for i, img in enumerate(images):
            status_text.text(f"Segmentation de l'image {i+1}/{len(images)}...")
            masks, flows, styles = model.eval(img, diameter=None)
            masks_all.append(masks)

            # Extraction des centroïdes
            labeled_mask = label(masks)
            props = regionprops(labeled_mask)
            for p in props:
                y, x = p.centroid
                centroids.append({"frame": i, "x": x, "y": y})

            progress_bar.progress((i+1)/len(images))  # mise à jour de la barre

        status_text.text("Segmentation terminée !")
        st.success(f"Segmentation terminée. {len(centroids)} centroïdes détectés.")

        df_centroids = pd.DataFrame(centroids)

        # ---------------------
        # Tracking avec TrackPy
        # ---------------------
        st.write("### Étape 2 : Tracking avec TrackPy")
        if not df_centroids.empty:
            tracks = tp.link_df(df_centroids, search_range=20, memory=3)

            # Calcul distance parcourue et vitesse moyenne par cellule
            stats = []
            for pid, group in tracks.groupby("particle"):
                group = group.sort_values("frame")
                dx = np.diff(group["x"].values)
                dy = np.diff(group["y"].values)
                dist = np.sum(np.sqrt(dx**2 + dy**2))
                vitesse = dist / max(1, (group["frame"].iloc[-1] - group["frame"].iloc[0]))
                stats.append({"particle": pid, "distance": dist, "vitesse": vitesse})

            stats_df = pd.DataFrame(stats)

            st.success(f"Tracking effectué : {tracks['particle'].nunique()} trajectoires identifiées.")
            st.dataframe(stats_df)

            # Sauvegarde CSV
            csv_path = os.path.join(tmp_dir, "trajectoires.csv")
            tracks.to_csv(csv_path, index=False)

            # ---------------------
            # Visualisation
            # ---------------------
            st.write("### Étape 3 : Visualisation")

            # Graphe des trajectoires avec légende et stats
            fig, ax = plt.subplots(figsize=(6, 6))
            for pid, group in tracks.groupby("particle"):
                ax.plot(group["x"], group["y"], marker="o", markersize=2, label=f"Cellule {pid}")
            ax.set_title("Trajectoires des cellules (avec légende)")
            ax.set_xlabel("X (pixels)")
            ax.set_ylabel("Y (pixels)")
            ax.legend(fontsize=8, loc="upper right")
            st.pyplot(fig)

            # Overlay sur la première image avec labels
            overlay = cv2.cvtColor(images[0], cv2.COLOR_GRAY2BGR)
            for _, row in tracks[tracks['frame'] == 0].iterrows():
                cv2.circle(overlay, (int(row['x']), int(row['y'])), 4, (0, 0, 255), -1)
                cv2.putText(overlay, str(int(row['particle'])), (int(row['x'])+5, int(row['y'])+5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            st.image(overlay, caption="Segmentation + centroïdes (frame 0)", channels="BGR")

            # ---------------------
            # Export
            # ---------------------
            st.download_button("Télécharger les trajectoires (CSV)", data=open(csv_path, "rb"), file_name="trajectoires.csv")
            st.info("Option future : envoi automatique vers cloud ou entraînement IA possible.")
        else:
            st.warning("Aucun centroïde détecté pour le tracking.")
else:
    st.info("Veuillez charger au moins une image et choisir un modèle pour commencer le traitement.")