import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Sequential
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
import numpy as np


# --- ✅ Adapter le chemin à ton dossier local ---
DATA_ROOT = os.path.join(os.path.dirname(__file__), "chest_xray")

# Vérifie que le dossier existe
assert os.path.exists(DATA_ROOT), f" Introuvable: {DATA_ROOT}. Vérifie le chemin."

# Dossiers internes
train_dir = os.path.join(DATA_ROOT, "train")
val_dir = os.path.join(DATA_ROOT, "val")
test_dir = os.path.join(DATA_ROOT, "test")

# --- 🎯 MODIFICATION ICI : DATA AUGMENTATION POUR LE TRAIN SET ---
train_datagen = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)
# Les ensembles de validation et de test restent seulement rescalés
val_datagen = ImageDataGenerator(rescale=1. / 255)
test_datagen = ImageDataGenerator(rescale=1. / 255)


train_data = train_datagen.flow_from_directory(
    train_dir, target_size=(150, 150), batch_size=32, class_mode='binary'
)
val_data = val_datagen.flow_from_directory(
    val_dir, target_size=(150, 150), batch_size=32, class_mode='binary'
)
test_data = test_datagen.flow_from_directory(
    test_dir, target_size=(150, 150), batch_size=32, class_mode='binary', shuffle=False
)

print(" Données prêtes avec Data Augmentation")
print(" Mapping dossiers -> labels:", train_data.class_indices)
print(" Nb images train:", train_data.samples)


"""def visualize_first_image(generator):
    images, labels = next(generator)
    first_image = images[0]
    first_label = labels[0]

    class_names = list(generator.class_indices.keys())
    # Attention: si vous utilisez train_data, l'image sera augmentée
    label_name = class_names[int(first_label)]

    plt.figure(figsize=(6, 5))
    plt.imshow(first_image)   # images déjà rescalées en [0,1]
    plt.title(f"Label: {label_name} (val: {first_label})")
    plt.axis('off')
    plt.show()

    print("🔍 Shape:", first_image.shape)
    print("🔢 Label numérique:", first_label)
    print("🏷️ Classe:", label_name)
    print(f"   Valeurs min/max: {first_image.min():.3f} / {first_image.max():.3f}")
    return first_image, first_label


print("📸 Visualisation de la première image d'entraînement:")
_ = visualize_first_image(train_data)"""


# --- 🎯 MODIFICATION ICI : ARCHITECTURE PLUS PROFONDE ---
model = Sequential([
    # Bloc 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3), padding='same'),
    MaxPooling2D(2, 2),

    # Bloc 2
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D(2, 2),

    # Bloc 3 (Ajout)
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D(2, 2),

    # Bloc 4 (Ajout)
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D(2, 2),

    GlobalAveragePooling2D(),  # Remplace Flatten pour réduire le nombre de paramètres

    Dense(64, activation='relu'),
    Dropout(0.5),  # Regularisation

    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()
print(" Modèle CNN plus profond prêt")

# Callbacks pour l'entraînement :
# 1. EarlyStopping pour éviter le surapprentissage (overfitting)
early_stopping = EarlyStopping(
    monitor='val_loss',     # Surveiller la perte de validation
    patience=5,             # Attendre 5 époques après le dernier gain
    restore_best_weights=True  # Charger les meilleurs poids à la fin
)
# 2. ModelCheckpoint pour sauvegarder le meilleur modèle
checkpoint = ModelCheckpoint(
    'best_pneumonia_model.h5',
    monitor='val_accuracy',
    save_best_only=True
)

# Petites steps pour un test rapide ; ajuste selon la taille de ton dataset
steps_per_epoch = max(1, train_data.samples // train_data.batch_size)
validation_steps = max(1, val_data.samples // val_data.batch_size)

"""# --- 🎯 MODIFICATION ICI : AUGMENTATION DES EPOQUES ET AJOUT DE CALLBACKS ---
history = model.fit(
    train_data,
    epochs=20,  # Entraînement sur un nombre d'époques raisonnable
    steps_per_epoch=steps_per_epoch,
    validation_data=val_data,
    validation_steps=validation_steps,
    callbacks=[early_stopping, checkpoint],  # Utilisation des callbacks
    verbose=1
)"""


# Re-définition du test_datagen et test_data (par sécurité, mais déjà fait plus haut)
test_datagen = ImageDataGenerator(rescale=1. / 255)

test_data = test_datagen.flow_from_directory(
    test_dir,                 # chemin vers le dossier test
    target_size=(150, 150),   # taille des images
    batch_size=32,
    class_mode='binary',
    shuffle=False             # important pour garder l'ordre
)

# Fonction de visualisation


def visualize_first_image(generator):
    # Récupérer le premier batch
    images, labels = next(generator)

    # Première image et son label (maintenons l'index 7 pour l'exemple)
    first_image = images[7]
    first_label = labels[7]

    # Mapping des labels
    class_names = list(generator.class_indices.keys())
    label_name = class_names[int(first_label)]

    # Affichage
    plt.figure(figsize=(8, 6))
    plt.imshow(first_image)
    plt.title(f"Label: {label_name} (Valeur: {first_label})")
    plt.axis('off')
    plt.show()

    print(f" Informations de l'image de test ")
    print(f"   - Shape: {first_image.shape}")
    print(f"   - Label numérique: {first_label}")
    print(f"   - Classe: {label_name}")
    print(f"   - Valeurs min/max: {first_image.min():.3f} / {first_image.max():.3f}")

    return first_image, first_label


# Visualisation de la première image du test set
print("Visualisation d'une image de test:")
first_test_image, first_test_label = visualize_first_image(test_data)

# --- 🎯 Étape cruciale : Évaluation du modèle sur l'ensemble de test ---
print("\n--- Évaluation du Modèle Final ---")
loss, accuracy = model.evaluate(test_data, verbose=0)
print(f" Test Loss: {loss:.4f}")
print(f" Test Accuracy: {accuracy:.4f}")


# --- 🎯 Remplacez ce chemin par celui de votre image de test ---
# Exemple d'une image de pneumonie :
# image_path = f"{DATA_ROOT}/test/PNEUMONIA/person10_bacteria_40.jpeg"
# Exemple d'une image normale :
# image_path = f"{DATA_ROOT}/test/NORMAL/IM-0001-0001.jpeg"

# Assurez-vous d'avoir un chemin d'accès correct à une image du dataset
# <--- METTEZ VOTRE CHEMIN ICI !
image_path = os.path.join(test_dir, "PNEUMONIA", "person83_bacteria_411.jpeg")

# 1. Charger et pré-traiter l'image


def load_and_preprocess_image(img_path, target_size=(150, 150)):
    # Charger l'image
    img = image.load_img(img_path, target_size=target_size)
    # Convertir l'image en tableau numpy
    img_array = image.img_to_array(img)
    # Ajouter une dimension de batch (pour qu'elle soit (1, 150, 150, 3))
    img_array = np.expand_dims(img_array, axis=0)
    # Normaliser les pixels (comme fait pendant l'entraînement)
    img_array /= 255.0
    return img_array


processed_image = load_and_preprocess_image(image_path)

# 2. Faire une prédiction
# `model.predict` retourne une probabilité entre 0 et 1
prediction_proba = model.predict(processed_image)[0][0]

# 3. Interpréter le résultat
# La classe 0 est 'NORMAL', la classe 1 est 'PNEUMONIA'
# (vous pouvez vérifier train_data.class_indices pour confirmation)
class_names = list(train_data.class_indices.keys())  # Récupérer les noms de classes

predicted_class_index = int(prediction_proba > 0.5)  # Si > 0.5, c'est PNEUMONIA (1), sinon NORMAL (0)
predicted_class_name = class_names[predicted_class_index]

# 4. Afficher l'image et le résultat
plt.figure(figsize=(6, 6))
plt.imshow(image.load_img(image_path, target_size=(150, 150)))
plt.title(f"Image Testée: {os.path.basename(image_path)}\n"
          f"Probabilité Pneumonia: {prediction_proba:.4f}\n"
          f"Classe Prédite: {predicted_class_name}")
plt.axis('off')
plt.show()

print(f"\n--- Résultat de la prédiction ---")
print(f"Probabilité de PNEUMONIA: {prediction_proba:.4f}")
print(f"Le modèle prédit que l'image est: {predicted_class_name}")

if predicted_class_name == "PNEUMONIA":
    print(" Attention: Le modèle détecte une pneumonie. Une vérification médicale est recommandée.")
else:
    print(" Le modèle indique que l'image est normale.")


# Le chemin de votre image (PNEUMONIA)
#image_path = "/content/drive/MyDrive/AI_classification/chest_xray/test/NORMAL/IM-0103-0001.jpeg"

# 1. Charger et pré-traiter l'image


def load_and_preprocess_image(img_path, target_size=(150, 150)):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array


processed_image = load_and_preprocess_image(image_path)

# --- 🎯 NOUVEAU : EXTRAIRE LA VRAIE CLASSE DU CHEMIN ---
# Le chemin est structuré comme ".../test/PNEUMONIA/..."
# La vraie classe est le nom du dossier parent de l'image.
true_class_name = os.path.basename(os.path.dirname(image_path))

# 2. Faire une prédiction
prediction_proba = model.predict(processed_image)[0][0]

# 3. Interpréter le résultat
class_names = list(train_data.class_indices.keys())

# Détermination de la classe prédite
predicted_class_index = int(prediction_proba > 0.5)
predicted_class_name = class_names[predicted_class_index]

# 4. Afficher l'image et le résultat
plt.figure(figsize=(6, 6))
plt.imshow(image.load_img(image_path, target_size=(150, 150)))
plt.title(f"Image: {os.path.basename(image_path)}\n"
          f"Vraie Classe: {true_class_name}\n"  # AFFICHER LA VRAIE CLASSE
          f"Probabilité Pneumonia: {prediction_proba:.4f}\n"
          f"Classe Prédite: {predicted_class_name}")
plt.axis('off')
plt.show()

print(f"\n--- Résultat de la prédiction ---")
print(f"Vraie Classe (Ground Truth): {true_class_name}")
print(f"Probabilité de PNEUMONIA: {prediction_proba:.4f}")
print(f"Classe Prédite par le Modèle: {predicted_class_name}")

# Ajouter une indication de succès ou d'échec
if predicted_class_name == true_class_name:
    print(f" La prédiction est CORRECTE.")
elif true_class_name == 'PNEUMONIA':
    print(f" La prédiction est FAUSSE : Le modèle a manqué une pneumonie (Faux Négatif).")
else:  # true_class_name == 'NORMAL'
    print(f" La prédiction est FAUSSE : Le modèle a détecté une pneumonie sur une image normale (Faux Positif).")
