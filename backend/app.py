"""
app.py - API Flask Complète pour Respira Nova
Fusionne la prédiction de pneumonie (CNN) et le chatbot médical (RAG)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from dotenv import load_dotenv
from PIL import Image
import io
import pandas as pd
import json

# Imports pour le chatbot
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ==================== CONFIGURATION ====================
app = Flask(__name__)
CORS(app)

# Configuration CNN
MODEL_PATH = 'best_pneumonia_model.h5'
model_cnn = None

# Charge les variables depuis le fichier .env
load_dotenv()
# Configuration Chatbot
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DATASET_FILE = 'data/respira_pulmo_chatbot_fr.jsonl'
VECTOR_DB_PATH = "chroma_db/chroma_db_pulmonaire"

# Variables globales chatbot
vectordb = None
qa_chain = None

# ==================== CHARGEMENT DU MODÈLE CNN ====================


def charger_modele_cnn():
    """Charge le modèle de prédiction de pneumonie"""
    global model_cnn
    try:
        model_cnn = load_model(MODEL_PATH)
        print(f"✅ Modèle CNN chargé avec succès depuis {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Erreur lors du chargement du modèle CNN: {e}")
        model_cnn = None

# ==================== FONCTIONS CHATBOT ====================


def charger_et_indexer_donnees(file_path: str):
    """Charge le .jsonl, le divise et l'indexe dans ChromaDB."""
    try:
        print(f"\n📚 Chargement du dataset: {file_path}")

        # 1. Chargement du .jsonl
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        df_dataset = pd.DataFrame(data)

        # 2. Construction du Corpus
        df_dataset['document_text'] = (
            "Type de donnée: " + df_dataset['type'].astype(str) + ". " +
            "Maladie: " + df_dataset['maladie'].fillna('Générique').astype(str) + ". " +
            "Symptômes associés: " + df_dataset['symptomes'].astype(str) + ". " +
            "Conditions/Facteurs de risque: " + df_dataset['conditions'].astype(str) + ". " +
            "Sévérité: " + df_dataset['severite'].fillna('N/A').astype(str) + ". " +
            "Conseils spécifiques: " + df_dataset['conseils'].fillna('N/A').astype(str) + ". " +
            "Orientation médicale: " + df_dataset['orientation'].fillna('N/A').astype(str) + ". " +
            "Réponse détaillée (contexte riche): " + df_dataset['response_template'].astype(str) + "."
        )

        documents = [doc_row['document_text'] for _, doc_row in df_dataset.iterrows()]
        print(f"✅ {len(documents)} documents chargés pour indexation.")

        # 3. Indexation
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        texts = text_splitter.create_documents(documents)

        print("⏳ Initialisation du modèle d'embeddings...")
        embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        print("⏳ Création/Mise à jour de la base de données vectorielle (ChromaDB)...")
        vectordb = Chroma.from_documents(
            documents=texts,
            embedding=embeddings,
            persist_directory=VECTOR_DB_PATH
        )
        vectordb.persist()
        print("✅ Indexation terminée.")
        return vectordb

    except FileNotFoundError:
        print(f"❌ Erreur: Le fichier '{file_path}' n'a pas été trouvé.")
        return None
    except Exception as e:
        print(f"❌ Erreur lors de l'indexation : {e}")
        return None


def initialiser_chatbot():
    """Initialise le chatbot RAG"""
    global vectordb, qa_chain

    try:
        print("\n" + "=" * 70)
        print("⏳ Initialisation du Chatbot RAG...")
        print("=" * 70)

        # Charger ou créer la base vectorielle
        if os.path.exists(VECTOR_DB_PATH):
            print("\n📚 Chargement de la base vectorielle existante...")
            embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
            vectordb = Chroma(
                persist_directory=VECTOR_DB_PATH,
                embedding_function=embeddings
            )
            print("✅ Base vectorielle chargée")
        else:
            print("\n📚 Création de la base vectorielle...")
            vectordb = charger_et_indexer_donnees(DATASET_FILE)
            if vectordb is None:
                print("❌ Impossible de créer la base vectorielle")
                return

        # Initialiser le LLM Gemini
        print("\n🤖 Initialisation de Gemini...")
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-pro",  # Utilisez gemini-pro au lieu de gemini-1.5-flash
            temperature=0.1,
            google_api_key=GEMINI_API_KEY
        )
        print("✅ Gemini initialisé")

        # Créer le Retriever
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})

        # Définir le prompt personnalisé
        prompt_template = """
        Tu es un assistant spécialisé en maladies pulmonaires, avec une expertise particulière sur les pneumonies.
        Ton rôle est d'analyser la question de l'utilisateur, de synthétiser les informations trouvées dans le 'CONTEXTE' ci-dessous et d'y répondre de manière claire, bienveillante et professionnelle.

        **ATTENTION:** Tu dois toujours inclure deux sections formatées clairement à la fin de ta réponse:
        1. **💡 Conseils de Vie (Healthy Lifestyle):** Des recommandations sur l'hygiène de vie, l'arrêt du tabac, l'activité physique adaptée, la gestion du stress et la vaccination (grippe, pneumocoque).
        2. **🚨 Orientation Médicale IMPÉRATIVE:** Rappeler fermement que tu n'es pas un médecin, que tes informations sont éducatives et que seul un professionnel de santé peut poser un diagnostic et prescrire un traitement. Souligne la nécessité de consulter rapidement en cas de symptômes graves.

        CONTEXTE (Informations extraites de la base de données) : {context}

        QUESTION : {question}

        RÉPONSE CLAIRE ET COMPLÈTE :
        """

        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )

        # Créer la chaîne RAG
        print("\n🔗 Création de la chaîne RAG...")
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=False,
            chain_type_kwargs={"prompt": PROMPT}
        )

        print("\n" + "=" * 70)
        print("✅ Chatbot RAG initialisé avec succès!")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"\n❌ Erreur lors de l'initialisation du chatbot:")
        print(f"   {str(e)}")
        import traceback
        traceback.print_exc()

# ==================== FONCTIONS CNN ====================


def preprocess_image(img):
    """Prétraite l'image pour la prédiction"""
    img = img.resize((150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

# ==================== ROUTES FLASK ====================


@app.route('/')
def home():
    """Route principale - Informations sur l'API"""
    return jsonify({
        'message': 'API Respira Nova - Diagnostic de Pneumonie & Chatbot Médical',
        'status': 'running',
        'services': {
            'cnn_model': model_cnn is not None,
            'chatbot': qa_chain is not None
        },
        'endpoints': {
            '/': 'GET - Informations sur l\'API',
            '/predict': 'POST - Prédiction de pneumonie (image)',
            '/api/chat': 'POST - Chatbot médical (JSON)',
            '/api/health': 'GET - Vérification de santé',
            '/test': 'GET - Test de l\'API'
        }
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Route de prédiction de pneumonie"""
    if model_cnn is None:
        return jsonify({'error': 'Modèle CNN non chargé'}), 500

    if 'image' not in request.files:
        return jsonify({'error': 'Aucune image fournie'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'Nom de fichier vide'}), 400

    try:
        # Lire et prétraiter l'image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))

        if img.mode != 'RGB':
            img = img.convert('RGB')

        processed_img = preprocess_image(img)

        # Faire la prédiction
        prediction = model_cnn.predict(processed_img, verbose=0)[0][0]
        probability = float(prediction)

        is_pneumonia = probability > 0.5
        predicted_class = 'PNEUMONIA' if is_pneumonia else 'NORMAL'

        return jsonify({
            'success': True,
            'probability': probability,
            'predicted_class': predicted_class,
            'is_pneumonia': is_pneumonia,
            'confidence': probability if is_pneumonia else (1 - probability)
        })

    except Exception as e:
        return jsonify({'error': f'Erreur lors de la prédiction: {str(e)}'}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    """Route pour le chatbot médical"""
    try:
        data = request.json
        question = data.get('question', '').strip()

        if not question:
            return jsonify({'success': False, 'error': 'Question vide'}), 400

        if not qa_chain:
            return jsonify({'success': False, 'error': 'Chatbot non initialisé'}), 500

        print(f"\n📝 Question reçue: {question}")

        # Obtenir la réponse du chatbot
        result = qa_chain.invoke({"query": question})

        print(f"✅ Réponse générée")

        return jsonify({
            'success': True,
            'question': question,
            'answer': result['result']
        })

    except Exception as e:
        print("❌ Erreur qa_chain.invoke:", e)
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/health')
def health():
    """Route de vérification de santé"""
    return jsonify({
        'status': 'healthy',
        'cnn_model_loaded': model_cnn is not None,
        'chatbot_initialized': qa_chain is not None,
        'vector_db_exists': os.path.exists(VECTOR_DB_PATH)
    })


@app.route('/test', methods=['GET'])
def test():
    """Route de test"""
    return jsonify({
        'message': 'API fonctionnelle',
        'endpoints': {
            '/': 'Informations sur l\'API',
            '/predict': 'POST - Envoyer une image pour prédiction',
            '/api/chat': 'POST - Poser une question au chatbot',
            '/api/health': 'GET - Vérifier la santé de l\'API',
            '/test': 'GET - Tester l\'API'
        }
    })


# ==================== DÉMARRAGE ====================
if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("🚀 Démarrage de l'API Respira Nova")
    print("=" * 70 + "\n")

    # 1. Charger le modèle CNN
    if os.path.exists(MODEL_PATH):
        charger_modele_cnn()
    else:
        print(f"⚠️  ATTENTION: Le fichier modèle '{MODEL_PATH}' n'existe pas!")
        print("   La prédiction d'images ne sera pas disponible.")

    # 2. Initialiser le chatbot
    if os.path.exists(DATASET_FILE) or os.path.exists(VECTOR_DB_PATH):
        initialiser_chatbot()
    else:
        print(f"\n⚠️  ATTENTION: Ni le dataset '{DATASET_FILE}' ni la base vectorielle '{VECTOR_DB_PATH}' n'existent!")
        print("   Le chatbot ne sera pas disponible.")

    # 3. Lancer le serveur
    print("\n" + "=" * 70)
    print("📍 API accessible sur: http://localhost:5000")
    print("📊 Testez avec: http://localhost:5000/api/health")
    print("=" * 70 + "\n")

    app.run(debug=True, host='0.0.0.0', port=5000)
