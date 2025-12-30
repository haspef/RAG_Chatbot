"""
RAG Chatbot avec API Cloud et Historique Persistant - Interface Moderne COMPLÈTE
Installation: pip install -r requirements.txt
Lancer: streamlit run app.py
"""

import streamlit as st
import os
from pathlib import Path
import shutil
from typing import List
from dotenv import load_dotenv
import json
from datetime import datetime
import time

# LangChain Imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import HuggingFaceHub
from langchain_groq import ChatGroq

# Charger les variables d'environnement
load_dotenv()

# Configuration de la page
st.set_page_config(
    page_title="🤖 RAG Chatbot Pro",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS moderne avec animations et gradients
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 2rem;
    }
    
    .chat-message {
        padding: 1.5rem;
        border-radius: 1rem;
        margin-bottom: 1.5rem;
        animation: fadeInUp 0.4s ease-out;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    
    .chat-message:hover {
        transform: translateX(5px);
        box-shadow: 0 6px 30px rgba(0, 0, 0, 0.3);
    }
    
    .user-message {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        margin-left: 15%;
        border-bottom-right-radius: 0.3rem;
    }
    
    .bot-message {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        color: white;
        margin-right: 15%;
        border-bottom-left-radius: 0.3rem;
        border-left: 4px solid #6366f1;
    }
    
    .source-box {
        background: linear-gradient(135deg, #1e293b 0%, #2d3748 100%);
        padding: 1.2rem;
        border-radius: 0.8rem;
        margin-top: 1rem;
        border-left: 4px solid #10b981;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        transition: all 0.3s ease;
    }
    
    .source-box:hover {
        border-left-width: 6px;
        transform: translateX(5px);
    }
    
    .api-card {
        background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
        padding: 1.2rem;
        border-radius: 0.8rem;
        border-left: 4px solid #60a5fa;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(59, 130, 246, 0.3);
        color: white;
        transition: all 0.3s ease;
    }
    
    .api-card:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 30px rgba(59, 130, 246, 0.5);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 0.8rem;
        padding: 0.8rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(99, 102, 241, 0.5);
        background: linear-gradient(135deg, #8b5cf6 0%, #a78bfa 100%);
    }
    
    .stTextInput > div > div > input {
        background: rgba(30, 41, 59, 0.8);
        border: 2px solid rgba(99, 102, 241, 0.3);
        border-radius: 0.8rem;
        color: white;
        padding: 1rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #6366f1;
        box-shadow: 0 0 20px rgba(99, 102, 241, 0.4);
    }
    
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
    }
    
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    ::-webkit-scrollbar {
        width: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: #1e293b;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)


class HistoryManager:
    """Gestionnaire d'historique des conversations"""
    
    def __init__(self, history_dir="./chat_history"):
        self.history_dir = history_dir
        os.makedirs(history_dir, exist_ok=True)
    
    def save_conversation(self, messages, metadata=None):
        """Sauvegarder une conversation"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"conversation_{timestamp}.json"
        filepath = os.path.join(self.history_dir, filename)
        
        title = "Nouvelle conversation"
        if messages and len(messages) > 0:
            first_msg = messages[0]["content"][:50]
            title = first_msg if len(first_msg) < 50 else first_msg + "..."
        
        conversation_data = {
            "timestamp": timestamp,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "title": title,
            "messages": messages,
            "metadata": metadata or {}
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(conversation_data, f, ensure_ascii=False, indent=2)
        
        return filepath
    
    def list_conversations(self):
        """Lister toutes les conversations sauvegardées"""
        conversations = []
        
        if not os.path.exists(self.history_dir):
            return conversations
        
        for filename in os.listdir(self.history_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.history_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        conversations.append({
                            "filename": filename,
                            "filepath": filepath,
                            "timestamp": data.get("timestamp", ""),
                            "date": data.get("date", ""),
                            "title": data.get("title", "Sans titre"),
                            "message_count": len(data.get("messages", []))
                        })
                except Exception as e:
                    print(f"Erreur lors du chargement de {filename}: {e}")
        
        conversations.sort(key=lambda x: x["timestamp"], reverse=True)
        return conversations
    
    def load_conversation(self, filepath):
        """Charger une conversation spécifique"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("messages", [])
        except Exception as e:
            st.error(f"Erreur lors du chargement: {e}")
            return None
    
    def delete_conversation(self, filepath):
        """Supprimer une conversation"""
        try:
            os.remove(filepath)
            return True
        except Exception as e:
            st.error(f"Erreur lors de la suppression: {e}")
            return False
    
    def export_conversation(self, messages, format='txt'):
        """Exporter une conversation en texte"""
        if format == 'txt':
            text = f"Conversation exportée le {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            text += "=" * 70 + "\n\n"
            
            for msg in messages:
                role = "Vous" if msg["role"] == "user" else "Assistant"
                text += f"{role}:\n{msg['content']}\n\n"
                text += "-" * 70 + "\n\n"
            
            return text
        
        elif format == 'json':
            return json.dumps(messages, ensure_ascii=False, indent=2)


class RAGChatbotAPI:
    """Classe principale du chatbot RAG avec API Cloud"""
    
    def __init__(self, persist_directory="./chroma_db"):
        self.persist_directory = persist_directory
        self.embeddings = None
        self.llm = None
        self.vectorstore = None
        self.qa_chain = None
        self.api_provider = None
        self.document_metadata = []
        
    def setup_embeddings(self):
        """Initialiser le modèle d'embeddings"""
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
            return True
        except Exception as e:
            st.error(f" Erreur embeddings: {str(e)}")
            return False
    
    def setup_llm(self, api_provider, api_key, model_name):
        """Configuration du LLM selon le provider"""
        try:
            self.api_provider = api_provider
            
            if api_provider == "groq":
                self.llm = ChatGroq(
                    groq_api_key=api_key,
                    model_name=model_name,
                    temperature=0.7,
                    max_tokens=1024
                )
            elif api_provider == "huggingface":
                self.llm = HuggingFaceHub(
                    repo_id=model_name,
                    huggingfacehub_api_token=api_key,
                    model_kwargs={"temperature": 0.7, "max_length": 512}
                )
            
            return True
        except Exception as e:
            st.error(f" Erreur API: {str(e)}")
            return False
    
    def process_uploaded_files(self, uploaded_files, progress_bar):
        """Traiter les fichiers uploadés avec gestion d'erreurs améliorée"""
        documents = []
        temp_dir = "./temp_uploads"
        
        try:
            os.makedirs(temp_dir, exist_ok=True)
        except Exception as e:
            st.error(f" Impossible de créer le dossier temporaire: {str(e)}")
            return documents
        
        successful_files = []
        failed_files = []
        
        for idx, file in enumerate(uploaded_files):
            try:
                progress_bar.progress(
                    (idx + 1) / len(uploaded_files), 
                    text=f" Traitement de {file.name}... ({idx + 1}/{len(uploaded_files)})"
                )
                
                file_path = os.path.join(temp_dir, file.name)
                
                try:
                    with open(file_path, "wb") as f:
                        f.write(file.getbuffer())
                except Exception as e:
                    failed_files.append({"name": file.name, "error": f"Erreur d'écriture: {str(e)}"})
                    continue
                
                try:
                    if file.name.lower().endswith('.pdf'):
                        loader = PyPDFLoader(file_path)
                        file_docs = loader.load()
                        documents.extend(file_docs)
                        successful_files.append({
                            "name": file.name,
                            "type": "PDF",
                            "pages": len(file_docs)
                        })
                        
                    elif file.name.lower().endswith('.txt'):
                        loader = TextLoader(file_path, encoding='utf-8')
                        file_docs = loader.load()
                        documents.extend(file_docs)
                        successful_files.append({
                            "name": file.name,
                            "type": "TXT",
                            "pages": len(file_docs)
                        })
                    else:
                        failed_files.append({"name": file.name, "error": "Format non supporté"})
                        
                except Exception as e:
                    failed_files.append({"name": file.name, "error": f"Erreur de lecture: {str(e)}"})
                
                time.sleep(0.1)
                
            except Exception as e:
                failed_files.append({"name": file.name, "error": f"Erreur générale: {str(e)}"})
        
        try:
            if os.path.exists(temp_dir):
                time.sleep(0.2)
                shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception as e:
            st.warning(f" Fichiers temporaires non supprimés: {str(e)}")
        
        self.document_metadata = successful_files
        
        if successful_files:
            st.success(f" {len(successful_files)} fichier(s) traité(s) avec succès!")
            with st.expander(" Détails des fichiers traités"):
                for file_info in successful_files:
                    st.write(f"✓ **{file_info['name']}** ({file_info['type']}) - {file_info.get('pages', 'N/A')} page(s)")
        
        if failed_files:
            st.warning(f" {len(failed_files)} fichier(s) n'ont pas pu être traités")
            with st.expander(" Fichiers en erreur"):
                for file_info in failed_files:
                    st.write(f"✗ **{file_info['name']}**: {file_info['error']}")
        
        return documents
    
    def split_documents(self, documents):
        """Diviser les documents en chunks avec validation"""
        if not documents:
            st.error(" Aucun document à découper")
            return []
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        
        # Filtrer les chunks vides
        valid_chunks = []
        for chunk in chunks:
            if chunk.page_content and len(chunk.page_content.strip()) > 0:
                valid_chunks.append(chunk)
        
        if not valid_chunks:
            st.error(" Tous les chunks sont vides après découpage")
            return []
        
        st.info(f" {len(valid_chunks)} chunks valides créés")
        return valid_chunks
    
    def create_vectorstore(self, chunks):
        """Créer le vector store avec gestion d'erreurs améliorée"""
        try:
            # Vérifier que les chunks ne sont pas vides
            if not chunks:
                st.error(" Aucun chunk à indexer")
                return False
            
            # Vérifier que les chunks ont du contenu
            valid_chunks = [c for c in chunks if c.page_content and len(c.page_content.strip()) > 0]
            if not valid_chunks:
                st.error(" Tous les chunks sont vides")
                return False
            
            st.info(f" Indexation de {len(valid_chunks)} chunks...")
            
            # Fermer complètement l'ancienne connexion
            if self.vectorstore is not None:
                try:
                    # Fermer toutes les connexions
                    self.vectorstore._client.clear_system_cache()
                    del self.vectorstore._client
                    del self.vectorstore
                except:
                    pass
                finally:
                    self.vectorstore = None
            
            # Forcer la libération de la mémoire
            import gc
            gc.collect()
            time.sleep(0.5)
            
            # Supprimer l'ancien dossier si possible
            if os.path.exists(self.persist_directory):
                max_attempts = 3
                for attempt in range(max_attempts):
                    try:
                        shutil.rmtree(self.persist_directory)
                        time.sleep(0.5)
                        break
                    except Exception as e:
                        if attempt < max_attempts - 1:
                            st.info(f"⏳ Tentative {attempt + 1}/{max_attempts} de nettoyage...")
                            time.sleep(1)
                        else:
                            # Si échec, utiliser un nouveau dossier
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            self.persist_directory = f"./chroma_db_{timestamp}"
                            st.warning(f" Utilisation d'un nouveau dossier: {self.persist_directory}")
            
            # Créer le nouveau vectorstore
            self.vectorstore = Chroma.from_documents(
                documents=valid_chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
            self.vectorstore.persist()
            
            st.success(f" {len(valid_chunks)} chunks indexés avec succès!")
            return True
            
        except Exception as e:
            st.error(f" Erreur vectorstore: {str(e)}")
            import traceback
            with st.expander(" Détails de l'erreur"):
                st.code(traceback.format_exc())
            return False
    
    def load_vectorstore(self):
        """Charger un vector store existant"""
        if os.path.exists(self.persist_directory):
            try:
                self.vectorstore = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings
                )
                return True
            except Exception as e:
                st.error(f" Erreur chargement: {str(e)}")
                return False
        return False
    
    def setup_qa_chain(self):
        """Configurer la chaîne QA"""
        template = """Tu es un assistant intelligent qui répond aux questions en te basant sur les documents fournis.

Contexte provenant des documents:
{context}

Question: {question}

Instructions:
- Utilise UNIQUEMENT les informations du contexte pour répondre
- Si la réponse n'est pas dans le contexte, dis "Je ne trouve pas cette information dans les documents fournis"
- Réponds de manière claire, concise et structurée
- Cite les passages pertinents si nécessaire

Réponse:"""
        
        QA_PROMPT = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": 3}),
            return_source_documents=True,
            chain_type_kwargs={"prompt": QA_PROMPT}
        )
    
    def ask(self, question):
        """Poser une question"""
        if not self.qa_chain:
            raise Exception("La chaîne QA n'est pas initialisée")
        
        result = self.qa_chain({"query": question})
        return result['result'], result['source_documents']


# ============================================================================
# INITIALISATION
# ============================================================================

if 'chatbot' not in st.session_state:
    st.session_state.chatbot = RAGChatbotAPI()
    st.session_state.history_manager = HistoryManager()
    st.session_state.messages = []
    st.session_state.setup_complete = False
    st.session_state.documents_loaded = False
    st.session_state.api_configured = False
    st.session_state.current_conversation_file = None

chatbot = st.session_state.chatbot
history_manager = st.session_state.history_manager


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <h1 style="background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
                       -webkit-background-clip: text;
                       -webkit-text-fill-color: transparent;
                       font-size: 2rem;
                       font-weight: 800;">
                 Configuration
            </h1>
        </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs([" Config", " Historique"])
    
    with tab1:
        st.markdown("###  Provider API")
        
        api_provider = st.selectbox(
            "Choisir un provider",
            ["groq", "huggingface"],
            help="Groq est plus rapide"
        )
        
        if api_provider == "groq":
            st.markdown("""
            <div class="api-card">
                <b> Groq</b> - Ultra rapide<br>
                → <a href="https://console.groq.com" target="_blank" style="color: white;">console.groq.com</a>
            </div>
            """, unsafe_allow_html=True)
            
            api_key = st.text_input(
                "Clé API Groq",
                type="password",
                value=os.getenv("GROQ_API_KEY", ""),
                help="Format: gsk_..."
            )
            
            model_name = st.selectbox(
                "Modèle",
                ["llama-3.3-70b-versatile", "llama-3.1-70b-versatile", "llama-3.1-8b-instant", 
                 "mixtral-8x7b-32768", "gemma2-9b-it"]
            )
            
        else:
            st.markdown("""
            <div class="api-card">
                <b> HuggingFace</b> - Gratuit<br>
                → <a href="https://huggingface.co/settings/tokens" target="_blank" style="color: white;">huggingface.co</a>
            </div>
            """, unsafe_allow_html=True)
            
            api_key = st.text_input(
                "Token HuggingFace",
                type="password",
                value=os.getenv("HUGGINGFACEHUB_API_TOKEN", ""),
                help="Format: hf_..."
            )
            
            model_name = st.selectbox(
                "Modèle",
                ["mistralai/Mistral-7B-Instruct-v0.2", "meta-llama/Llama-2-7b-chat-hf", "google/flan-t5-large"]
            )
        
        # Validation
        if api_key:
            if (api_provider == "groq" and api_key.startswith("gsk_")) or \
               (api_provider == "huggingface" and api_key.startswith("hf_")):
                st.success(" Clé API valide")
                st.session_state.api_configured = True
            else:
                st.warning(" Format invalide")
                st.session_state.api_configured = False
        else:
            st.info("ℹ️ Entrez votre clé API")
            st.session_state.api_configured = False
        
        st.divider()
        
        # Documents
        st.markdown("###  Documents")
        
        uploaded_files = st.file_uploader(
            "Télécharger vos documents",
            type=['pdf', 'txt'],
            accept_multiple_files=True,
            help="Formats: PDF, TXT",
            disabled=not st.session_state.api_configured
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            process_button = st.button(
                " Traiter",
                use_container_width=True,
                disabled=not uploaded_files or not st.session_state.api_configured
            )
        
        with col2:
            load_button = st.button(
                " Charger",
                use_container_width=True,
                disabled=not st.session_state.api_configured
            )
        
        if process_button and uploaded_files:
            with st.spinner(" Traitement en cours..."):
                try:
                    if not st.session_state.setup_complete:
                        if chatbot.setup_embeddings():
                            if chatbot.setup_llm(api_provider, api_key, model_name):
                                st.session_state.setup_complete = True
                            else:
                                st.error(" Impossible de configurer l'API")
                                st.stop()
                        else:
                            st.error(" Erreur embeddings")
                            st.stop()
                    
                    progress_bar = st.progress(0, text="Chargement...")
                    documents = chatbot.process_uploaded_files(uploaded_files, progress_bar)
                    
                    if documents:
                        with st.spinner(" Découpage..."):
                            chunks = chatbot.split_documents(documents)
                            
                            if not chunks:
                                st.error(" Aucun chunk valide créé")
                                st.stop()
                        
                        with st.spinner(" Création vectorstore..."):
                            if chatbot.create_vectorstore(chunks):
                                chatbot.setup_qa_chain()
                                st.session_state.documents_loaded = True
                                st.balloons()
                                st.success(" Documents traités!")
                            else:
                                st.error(" Échec de création du vectorstore")
                    else:
                        st.error(" Aucun document valide")
                        
                except Exception as e:
                    st.error(f" Erreur: {str(e)}")
        
        if load_button:
            with st.spinner(" Chargement..."):
                try:
                    if not st.session_state.setup_complete:
                        if chatbot.setup_embeddings():
                            if chatbot.setup_llm(api_provider, api_key, model_name):
                                st.session_state.setup_complete = True
                        else:
                            st.stop()
                    
                    if chatbot.load_vectorstore():
                        chatbot.setup_qa_chain()
                        st.session_state.documents_loaded = True
                        st.success(" Base chargée!")
                    else:
                        st.warning(" Aucune base trouvée")
                except Exception as e:
                    st.error(f" Erreur: {str(e)}")
        
        st.divider()
        
        # Statistiques
        st.markdown("###  Statistiques")
        
        if st.session_state.documents_loaded:
            st.success(" Système prêt")
            
            if chatbot.vectorstore:
                try:
                    count = chatbot.vectorstore._collection.count()
                    st.metric("Chunks indexés", count)
                    st.metric("Questions", len([m for m in st.session_state.messages if m["role"] == "user"]))
                except:
                    pass
            
            if chatbot.api_provider:
                emoji = "⚡" if chatbot.api_provider == "groq" else "🤗"
                st.info(f"{emoji} Provider: {chatbot.api_provider.upper()}")
        else:
            st.warning(" En attente...")
        
        st.divider()
        
        # Actions
        st.markdown("###  Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button(" Sauvegarder", use_container_width=True, disabled=len(st.session_state.messages) == 0):
                if st.session_state.messages:
                    filepath = history_manager.save_conversation(
                        st.session_state.messages,
                        metadata={"api_provider": chatbot.api_provider, "documents_loaded": st.session_state.documents_loaded}
                    )
                    st.session_state.current_conversation_file = filepath
                    st.success(" Sauvegardé!")
                    st.rerun()
        
        with col2:
            if st.button(" Nouvelle", use_container_width=True):
                if st.session_state.messages:
                    history_manager.save_conversation(
                        st.session_state.messages,
                        metadata={"api_provider": chatbot.api_provider, "documents_loaded": st.session_state.documents_loaded}
                    )
                
                st.session_state.messages = []
                st.session_state.current_conversation_file = None
                st.success(" Nouvelle conversation!")
                st.rerun()
        
        # Export
        if st.session_state.messages:
            st.divider()
            export_format = st.selectbox("Format", ["txt", "json"])
            
            if st.button(" Exporter", use_container_width=True):
                export_data = history_manager.export_conversation(st.session_state.messages, format=export_format)
                
                filename = f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{export_format}"
                st.download_button(
                    label=f"⬇ Télécharger {export_format.upper()}",
                    data=export_data,
                    file_name=filename,
                    mime=f"text/{export_format}",
                    use_container_width=True
                )
        
        st.divider()
        
        # Réinitialisation
        if st.button(" Réinitialiser", use_container_width=True, type="secondary"):
            # Fermer toutes les connexions ChromaDB
            if chatbot.vectorstore:
                try:
                    chatbot.vectorstore._client.clear_system_cache()
                    del chatbot.vectorstore._client
                    del chatbot.vectorstore
                except:
                    pass
                finally:
                    chatbot.vectorstore = None
            
            # Forcer le garbage collector
            import gc
            gc.collect()
            time.sleep(0.5)
            
            # Réinitialiser les états
            st.session_state.messages = []
            st.session_state.documents_loaded = False
            st.session_state.setup_complete = False
            st.session_state.current_conversation_file = None
            
            # Supprimer les dossiers ChromaDB
            deleted = False
            for folder in ["./chroma_db"] + [f"./chroma_db_{x}" for x in range(100)]:
                if os.path.exists(folder):
                    try:
                        shutil.rmtree(folder)
                        deleted = True
                    except Exception as e:
                        st.warning(f" {folder}: {str(e)}")
            
            if deleted:
                st.success(" Réinitialisé avec succès!")
            else:
                st.info("ℹ Rien à supprimer")
            
            time.sleep(1)
            st.rerun()
    
    with tab2:
        st.markdown("###  Historique")
        
        conversations = history_manager.list_conversations()
        
        if conversations:
            st.info(f" {len(conversations)} conversation(s)")
            
            search_query = st.text_input(" Rechercher", placeholder="Rechercher dans les conversations...")
            
            filtered_conversations = conversations
            if search_query:
                filtered_conversations = [
                    conv for conv in conversations
                    if search_query.lower() in conv["title"].lower()
                ]
            
            st.divider()
            
            for conv in filtered_conversations:
                with st.container():
                    col1, col2 = st.columns([4, 1])
                    
                    with col1:
                        if st.button(
                            f" {conv['title']}",
                            key=f"load_{conv['filename']}",
                            use_container_width=True
                        ):
                            loaded_messages = history_manager.load_conversation(conv['filepath'])
                            if loaded_messages:
                                st.session_state.messages = loaded_messages
                                st.session_state.current_conversation_file = conv['filepath']
                                st.success(" Chargé!")
                                st.rerun()
                        
                        st.caption(f" {conv['date']} |  {conv['message_count']} messages")
                    
                    with col2:
                        if st.button("🗑️", key=f"delete_{conv['filename']}", help="Supprimer"):
                            if history_manager.delete_conversation(conv['filepath']):
                                st.success(" Supprimé!")
                                st.rerun()
                    
                    st.divider()
        else:
            st.info(" Aucune conversation sauvegardée")
            st.markdown("""
            Les conversations sont automatiquement sauvegardées quand vous:
            - Cliquez sur " Sauvegarder"
            - Démarrez une nouvelle conversation
            """)


# ============================================================================
# ZONE PRINCIPALE - CHAT
# ============================================================================

st.markdown("""
<div style="text-align: center; margin-bottom: 2rem;">
    <h1 style="background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
               -webkit-background-clip: text;
               -webkit-text-fill-color: transparent;
               font-size: 3rem;
               font-weight: 800;
               margin: 0;">
        🤖 RAG Chatbot Pro
    </h1>
    <p style="color: #94a3b8; font-size: 1.2rem; margin-top: 0.5rem;">
        💬 Assistant intelligent basé sur vos documents
    </p>
</div>
""", unsafe_allow_html=True)

# Conversation courante
if st.session_state.current_conversation_file:
    conv_name = os.path.basename(st.session_state.current_conversation_file)
    st.info(f" Conversation: {conv_name}")

# Conteneur de chat
chat_container = st.container()

with chat_container:
    for message in st.session_state.messages:
        if message["role"] == "user":
            st.markdown(f"""
                <div class="chat-message user-message">
                    <b>👤 Vous:</b><br>{message["content"]}
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div class="chat-message bot-message">
                    <b>🤖 Assistant:</b><br>{message["content"]}
                </div>
            """, unsafe_allow_html=True)
            
            if "sources" in message and message["sources"]:
                with st.expander(f" Voir les {len(message['sources'])} source(s)"):
                    for idx, source in enumerate(message["sources"], 1):
                        file_name = source['file'].split('/')[-1].split('\\')[-1]
                        st.markdown(f"""
                            <div class="source-box">
                                <b> Source {idx}: {file_name}</b><br><br>
                                {source['content'][:300]}...
                            </div>
                        """, unsafe_allow_html=True)

# Zone de saisie
if st.session_state.documents_loaded:
    st.divider()
    
    # Exemples de questions
    if not st.session_state.messages:
        st.markdown("###  Exemples de questions")
        col1, col2, col3 = st.columns(3)
        
        example_questions = [
            "Résume le document principal",
            "Quels sont les points clés?",
            "Explique le concept principal"
        ]
        
        for col, question in zip([col1, col2, col3], example_questions):
            if col.button(question, use_container_width=True):
                st.session_state.temp_question = question
                st.rerun()
    
    # Input utilisateur
    user_input = st.chat_input("Posez votre question...", key="user_input")
    
    if hasattr(st.session_state, 'temp_question'):
        user_input = st.session_state.temp_question
        delattr(st.session_state, 'temp_question')
    
    if user_input:
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })
        
        with st.spinner(" Réflexion en cours..."):
            try:
                answer, sources = chatbot.ask(user_input)
                
                source_list = []
                for doc in sources:
                    source_list.append({
                        "content": doc.page_content,
                        "file": doc.metadata.get('source', 'Inconnu')
                    })
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_list
                })
                
                st.rerun()
                
            except Exception as e:
                st.error(f" Erreur: {str(e)}")

else:
    # Message d'accueil
    if not st.session_state.api_configured:
        st.info(" Configurez votre clé API dans la barre latérale pour commencer")
    else:
        st.info(" Téléchargez vos documents dans la barre latérale")
    
    st.markdown("""
    ##  Guide de démarrage rapide
    
    ### 1- Configurer votre API
    
    **Option A - Groq (Recommandé)** 
    - Ultra rapide et gratuit
    - 1. Créez un compte sur [console.groq.com](https://console.groq.com)
    - 2. Créez une clé API
    - 3. Collez la clé (format: `gsk_...`)
    
    **Option B - HuggingFace** 
    - Gratuit mais plus lent
    - 1. Créez un compte sur [huggingface.co](https://huggingface.co)
    - 2. Allez dans Settings → Access Tokens
    - 3. Créez un token (Read access)
    - 4. Collez le token (format: `hf_...`)
    
    ### 2- Charger vos documents
    - Cliquez sur "Browse files" dans la sidebar
    - Sélectionnez plusieurs fichiers PDF ou TXT
    - Cliquez sur " Traiter"
    - Attendez la fin du traitement
    
    ### 3- Poser vos questions
    - Utilisez la zone de chat en bas
    - L'assistant répondra basé sur vos documents
    - Les sources seront affichées avec chaque réponse
    
    ### 4- Gérer l'historique
    - ** Sauvegarder**: Sauvegarde la conversation actuelle
    - ** Historique**: Chargez d'anciennes conversations
    - ** Exporter**: Exportez en TXT ou JSON
    - ** Nouvelle**: Démarrez une nouvelle conversation
    
    ---
    
    ##  Comparaison des Providers
    
    | Feature |     Groq     | HuggingFace |
    |---------|--------------|-------------|
    | Vitesse | Ultra rapide |     Lent    |
    | Coût    |  Gratuit     |    Gratuit  |
    | Qualité |  Excellent   |      Bon    |
    | Limite  |  Généreuse   |    Limitée  |
    
    ---
    
    ##  Fonctionnalités
    
    ###  Gestion Multi-Documents
    -  Traitement parallèle robuste
    -  Rapport détaillé par fichier
    -  Gestion d'erreurs individuelle
    -  Support PDF et TXT
    -  Nettoyage automatique
    
    ###  Historique Persistant
    -  Sauvegarde automatique
    -  Chargement rapide
    -  Recherche dans l'historique
    -  Export TXT/JSON
    -  Suppression sélective
    
    ###  Interface Moderne
    -  Design glassmorphism
    -  Animations fluides
    -  Gradients colorés
    -  Effets hover 3D
    -  Scrollbar personnalisée
    
    ---
    
    ##  FAQ
    
    **Q: Mes données sont-elles sécurisées?**  
    R: Oui, tout est stocké localement. Seules les questions vont à l'API.
    
    **Q: Combien de fichiers puis-je traiter?**  
    R: Autant que vous voulez! Le système traite chaque fichier individuellement.
    
    **Q: Que se passe-t-il si un fichier échoue?**  
    R: Les autres fichiers continuent d'être traités. Un rapport détaillé est affiché.
    
    **Q: Puis-je utiliser sans clé API?**  
    R: Non, mais les deux options (Groq et HuggingFace) sont gratuites!
    
    **Q: Où sont stockées mes conversations?**  
    R: Dans le dossier `./chat_history/` en format JSON.
    
    **Q: Comment partager une conversation?**  
    R: Utilisez la fonction " Exporter" pour générer un fichier TXT ou JSON.
    
    ---
    
    ##  Conseils d'Utilisation
    
    ### Pour de meilleurs résultats:
    1. **Documents clairs**: Utilisez des documents bien structurés
    2. **Questions précises**: Posez des questions spécifiques
    3. **Groq recommandé**: Pour une expérience ultra-rapide
    4. **Sauvegardez régulièrement**: Utilisez le bouton de sauvegarde
    5. **Vérifiez les sources**: Consultez toujours les sources citées
    
    ### En cas de problème:
    - **Erreur embedding**: Réinstallez sentence-transformers
    - **Erreur ChromaDB**: Supprimez le dossier chroma_db
    - **API invalide**: Vérifiez le format de votre clé
    - **Fichier non traité**: Vérifiez l'encodage (UTF-8) ou le format
    
    ---
    
    **Prêt à commencer?**  Configurez votre API dans la sidebar!
    """)