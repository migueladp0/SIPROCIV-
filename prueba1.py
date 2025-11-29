# Instalar dependencias necesarias en Colab
!pip install spacy scikit-learn pandas numpy matplotlib seaborn joblib
!python -m spacy download es_core_news_sm

import pandas as pd
import numpy as np
import re
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

class SIPROCIVPipeline:
    """
    Pipeline completo de Procesamiento de Lenguaje Natural para trámites migratorios
    """
    
    def __init__(self):
        self.nlp = None
        self.vectorizer = None
        self.classifier = None
        self.label_encoder = None
        self.trained = False
        self.load_spanish_model()
        
    def load_spanish_model(self):
        """Carga el modelo de español de spaCy"""
        try:
            self.nlp = spacy.load("es_core_news_sm")
            print("✅ Modelo de español cargado correctamente")
        except OSError:
            print("❌ Modelo de español no encontrado. Descargando...")
            import subprocess
            import sys
            subprocess.run([sys.executable, "-m", "spacy", "download", "es_core_news_sm"])
            self.nlp = spacy.load("es_core_news_sm")
            print("✅ Modelo de español descargado y cargado correctamente")
    
    def preprocess_text(self, text):
        """
        Preprocesamiento completo del texto
        """
        if not text or pd.isna(text):
            return ""
        
        # Limpieza básica
        text = str(text).lower().strip()
        
        # Procesamiento con spaCy
        doc = self.nlp(text)
        
        # Tokenización, lematización y filtrado
        tokens = []
        for token in doc:
            # Excluir stop words, puntuación y espacios
            if not token.is_stop and not token.is_punct and not token.is_space:
                # Usar lema (forma raíz)
                lemma = token.lemma_
                # Filtrar tokens muy cortos (excepto números)
                if len(lemma) > 1 or lemma.isdigit():
                    tokens.append(lemma)
        
        return " ".join(tokens)
    
    def extract_entities(self, text):
        """
        Extracción de entidades nombradas específicas para trámites migratorios
        """
        doc = self.nlp(text)
        entities = {
            'PERSON': [],
            'DOCUMENT': [],
            'DATE': [],
            'LOC': [],
            'TRAMITE': [],
            'ACTION': []
        }
        
        # Entidades reconocidas por spaCy
        for ent in doc.ents:
            if ent.label_ in ['PER', 'PERSON']:
                entities['PERSON'].append(ent.text)
            elif ent.label_ in ['DATE', 'TIME']:
                entities['DATE'].append(ent.text)
            elif ent.label_ in ['LOC', 'GPE']:
                entities['LOC'].append(ent.text)
        
        # Extracción personalizada para documentos migratorios
        entities['DOCUMENT'] = self._extract_documents(text)
        entities['TRAMITE'] = self._extract_tramites(text)
        entities['ACTION'] = self._extract_actions(text)
        
        return entities
    
    def _extract_documents(self, text):
        """Extrae números de documento venezolanos"""
        patterns = [
            r'[vV][-\s]?(\d{1,3}[\.\s]?\d{3}[\.\s]?\d{3})',  # V-123.456.789
            r'cedula\s+([veVE][-\s]?\d{6,9})',  # cédula V-123456
            r'pasaporte\s+([a-zA-Z0-9]{6,12})',  # pasaporte ABC123
        ]
        
        documents = []
        for pattern in patterns:
            matches = re.findall(pattern, text)
            documents.extend(matches)
        
        return documents
    
    def _extract_tramites(self, text):
        """Identifica tipos de trámite migratorio"""
        tramites_keywords = {
            'PPT': ['ppt', 'permiso protección temporal', 'protección temporal'],
            'PEP': ['pep', 'permiso especial permanencia', 'permiso especial'],
            'NACIONALIDAD': ['nacionalidad', 'ciudadanía', 'nacionalizacion'],
            'VISA': ['visa', 'visado'],
            'RENOVACION': ['renovar', 'renovación', 'renovando']
        }
        
        detected_tramites = []
        text_lower = text.lower()
        
        for tramite, keywords in tramites_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                detected_tramites.append(tramite)
        
        return detected_tramites
    
    def _extract_actions(self, text):
        """Identifica acciones solicitadas"""
        action_keywords = {
            'RENOVAR': ['renovar', 'renovación', 'renuevo'],
            'SOLICITAR': ['solicitar', 'aplicar', 'pedir', 'necesito'],
            'CONSULTAR': ['consultar', 'preguntar', 'información', 'requisitos'],
            'ESTADO': ['estado', 'seguimiento', 'como va'],
            'PROBLEMA': ['problema', 'error', 'no funciona', 'difícil']
        }
        
        detected_actions = []
        text_lower = text.lower()
        
        for action, keywords in action_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                detected_actions.append(action)
        
        return detected_actions
    
    def train_classifier(self, texts, labels, model_type='svm'):
        """
        Entrena el clasificador de intenciones
        """
        print("🔧 Entrenando clasificador...")
        
        # Preprocesar textos
        processed_texts = [self.preprocess_text(text) for text in texts]
        
        # Codificar etiquetas
        self.label_encoder = LabelEncoder()
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Vectorización TF-IDF
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2)
        )
        
        X = self.vectorizer.fit_transform(processed_texts)
        
        # Seleccionar y entrenar modelo
        if model_type == 'svm':
            self.classifier = SVC(
                kernel='linear',
                probability=True,
                random_state=42
            )
        else:  # naive_bayes
            self.classifier = MultinomialNB(alpha=0.1)
        
        # Entrenamiento
        self.classifier.fit(X, encoded_labels)
        
        # Validación cruzada
        cv_scores = cross_val_score(self.classifier, X, encoded_labels, cv=5)
        print(f"✅ Precisión validación cruzada: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
        
        self.trained = True
        return cv_scores.mean()
    
    def predict_intent(self, text):
        """
        Predice la intención de un texto
        """
        if not self.trained:
            raise Exception("❌ Modelo no entrenado. Ejecuta train_classifier primero.")
        
        # Preprocesar texto
        processed_text = self.preprocess_text(text)
        
        # Vectorizar
        X = self.vectorizer.transform([processed_text])
        
        # Predecir
        probabilities = self.classifier.predict_proba(X)[0]
        predicted_class_idx = probabilities.argmax()
        confidence = probabilities[predicted_class_idx]
        
        # Decodificar clase
        intent = self.label_encoder.inverse_transform([predicted_class_idx])[0]
        
        return intent, confidence, probabilities
    
    def process_query(self, user_query):
        """
        Procesa una consulta completa del usuario
        """
        print(f"\n🔍 Procesando consulta: '{user_query}'")
        
        # 1. Preprocesamiento
        processed_text = self.preprocess_text(user_query)
        print(f"📝 Texto procesado: {processed_text}")
        
        # 2. Clasificación de intención
        if self.trained:
            intent, confidence, probabilities = self.predict_intent(user_query)
            print(f"🎯 Intención detectada: {intent} ({confidence:.1%} confianza)")
            
            # Mostrar probabilidades de todas las clases
            for i, prob in enumerate(probabilities):
                class_name = self.label_encoder.inverse_transform([i])[0]
                print(f"   {class_name}: {prob:.1%}")
        else:
            intent, confidence = "NO_TRAINED", 0.0
            print("⚠️  Modelo no entrenado, usando clasificación básica")
        
        # 3. Extracción de entidades
        entities = self.extract_entities(user_query)
        print("🏷️  Entidades extraídas:")
        for entity_type, values in entities.items():
            if values:
                print(f"   {entity_type}: {values}")
        
        # 4. Generar respuesta
        response = self.generate_response(intent, entities, confidence)
        
        return {
            'original_query': user_query,
            'processed_text': processed_text,
            'intent': intent,
            'confidence': confidence,
            'entities': entities,
            'response': response
        }
    
    def generate_response(self, intent, entities, confidence):
        """
        Genera una respuesta basada en la intención y entidades
        """
        # Base de conocimiento de respuestas
        response_templates = {
            'RENOVACION_PPT': {
                'template': "Para renovar su PPT{persona}, necesitará: cédula venezolana vigente, formulario de solicitud, 2 fotos 3x4{ciudad}. Puede agendar cita en migracióncolombia.gov.co",
                'requirements': ['DOCUMENT', 'PERSON']
            },
            'SOLICITUD_PEP': {
                'template': "Para solicitar el PEP{persona}, requiere: pasaporte vigente, cédula venezolana, certificado de antecedentes{ciudad}. Consulte requisitos completos en migracióncolombia.gov.co",
                'requirements': ['DOCUMENT', 'PERSON']
            },
            'CONSULTA_REQUISITOS': {
                'template': "Los requisitos para {tramite} incluyen: documento de identidad vigente, formulario de solicitud y fotos recientes. ¿Para qué trámite específico necesita información?",
                'requirements': ['TRAMITE']
            },
            'ESTADO_TRAMITE': {
                'template': "Para consultar el estado de su trámite{persona}, necesitará el número de radicado. Puede verificarlo en la plataforma web de Migración Colombia.",
                'requirements': ['PERSON']
            },
            'DEFAULT': {
                'template': "Hemos recibido su consulta sobre trámites migratorios. Un especialista se comunicará con usted para brindarle información detallada.",
                'requirements': []
            }
        }
        
        # Seleccionar plantilla
        template_data = response_templates.get(intent, response_templates['DEFAULT'])
        template = template_data['template']
        
        # Personalizar respuesta
        persona = ""
        if entities.get('PERSON'):
            persona = f", {entities['PERSON'][0]}"
        
        ciudad = ""
        if entities.get('LOC'):
            ciudad = f" y comprobante de domicilio en {entities['LOC'][0]}"
        
        tramite = ""
        if entities.get('TRAMITE'):
            tramite = entities['TRAMITE'][0].lower()
        
        # Aplicar personalización
        response = template.format(
            persona=persona,
            ciudad=ciudad,
            tramite=tramite
        )
        
        # Agregar nivel de confianza si es bajo
        if confidence < 0.7:
            response += "\n\n⚠️  Nota: Si esta respuesta no responde a su consulta, por favor proporcione más detalles."
        
        return response
    
    def save_model(self, filepath='siprociv_model.pkl'):
        """Guarda el modelo entrenado"""
        if not self.trained:
            raise Exception("❌ No hay modelo entrenado para guardar")
        
        model_data = {
            'vectorizer': self.vectorizer,
            'classifier': self.classifier,
            'label_encoder': self.label_encoder
        }
        
        joblib.dump(model_data, filepath)
        print(f"✅ Modelo guardado en {filepath}")
    
    def load_model(self, filepath='siprociv_model.pkl'):
        """Carga un modelo previamente entrenado"""
        try:
            model_data = joblib.load(filepath)
            self.vectorizer = model_data['vectorizer']
            self.classifier = model_data['classifier']
            self.label_encoder = model_data['label_encoder']
            self.trained = True
            print(f"✅ Modelo cargado desde {filepath}")
        except FileNotFoundError:
            print(f"❌ Archivo de modelo no encontrado: {filepath}")

# Función para crear dataset de ejemplo
def create_sample_dataset():
    """
    Crea un dataset de ejemplo para entrenamiento
    """
    sample_data = {
        'text': [
            "Necesito renovar mi PPT que vence en diciembre",
            "Quiero solicitar el Permiso Especial de Permanencia PEP",
            "¿Cuáles son los requisitos para la nacionalidad?",
            "Cómo está mi trámite de visa",
            "Renovar permiso de protección temporal",
            "Solicitar PEP como profesional venezolano",
            "Requisitos para ciudadanía colombiana",
            "Estado de mi solicitud de PPT",
            "Mi PPT se vence pronto, qué debo hacer",
            "Quiero aplicar para el permiso especial",
            "Documentos necesarios para visa de trabajo",
            "Cómo renuevo mi permiso temporal",
            "Consulta sobre nacionalidad por residencia",
            "Seguimiento de trámite migratorio",
            "Renovación de permiso venezolano"
        ],
        'label': [
            'RENOVACION_PPT',
            'SOLICITUD_PEP', 
            'CONSULTA_REQUISITOS',
            'ESTADO_TRAMITE',
            'RENOVACION_PPT',
            'SOLICITUD_PEP',
            'CONSULTA_REQUISITOS',
            'ESTADO_TRAMITE',
            'RENOVACION_PPT',
            'SOLICITUD_PEP',
            'CONSULTA_REQUISITOS',
            'RENOVACION_PPT',
            'CONSULTA_REQUISITOS',
            'ESTADO_TRAMITE',
            'RENOVACION_PPT'
        ]
    }
    
    return pd.DataFrame(sample_data)

# Ejemplo de uso
if __name__ == "__main__":
    # Crear instancia del pipeline
    print("🚀 Inicializando SIPROCIV Pipeline...")
    pipeline = SIPROCIVPipeline()
    
    # Crear y entrenar con dataset de ejemplo
    print("📊 Creando dataset de entrenamiento...")
    df = create_sample_dataset()
    
    print("🔧 Entrenando modelo...")
    accuracy = pipeline.train_classifier(df['text'], df['label'])
    print(f"✅ Modelo entrenado con precisión: {accuracy:.1%}")
    
    # Probar con consultas de ejemplo
    test_queries = [
        "Hola, quiero renovar mi PPT que vence el 15 de diciembre. Mi nombre es Carlos Pérez",
        "¿Qué documentos necesito para el PEP? Soy ingeniero venezolano",
        "Cómo va mi trámite de nacionalidad",
        "Necesito información sobre requisitos para visa de trabajo"
    ]
    
    print("\n" + "="*60)
    print("🧪 PROBANDO CONSULTAS DE EJEMPLO")
    print("="*60)
    
    results = []
    for i, query in enumerate(test_queries, 1):
        print(f"\n--- Consulta {i} ---")
        result = pipeline.process_query(query)
        print(f"\n💬 Respuesta: {result['response']}")
        results.append(result)
        print("-" * 50)
    
    # Guardar modelo
    pipeline.save_model('siprociv_model.pkl')
    
    print("\n🎉 Pipeline SIPROCIV ejecutado exitosamente!")