from pathlib import Path
import re
import string
import pandas as pd
import streamlit as st
import nltk
from joblib import load
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

root = Path(__file__).resolve().parent
models_dir = root / 'outputs' / 'models'
reports_dir = root / 'outputs' / 'reports'

for resource in ['stopwords', 'punkt', 'wordnet', 'omw-1.4']:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

model = load(models_dir / 'best_ticket_type_model.pkl')
priority_model = load(models_dir / 'best_priority_model.pkl')
vectorizer = load(models_dir / 'tfidf_vectorizer.pkl')
label_encoder_type = load(models_dir / 'label_encoder_type.pkl')
label_encoder_priority = load(models_dir / 'label_encoder_priority.pkl')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


@st.cache_data(show_spinner=False)
def load_comparison_data() -> pd.DataFrame:
    comparison_path = reports_dir / 'model_comparison.csv'
    if comparison_path.exists():
        return pd.read_csv(comparison_path)
    return pd.DataFrame(columns=['model', 'accuracy', 'precision', 'recall', 'f1', 'train_time', 'prediction_time'])


@st.cache_data(show_spinner=False)
def load_summary_text() -> str:
    summary_path = reports_dir / 'project_summary.txt'
    if summary_path.exists():
        for encoding in ['utf-8', 'utf-8-sig', 'cp1252', 'latin-1']:
            try:
                return summary_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
    return 'No summary available.'


def preprocess_text(text: str) -> str:
    if not text:
        return ''
    text = str(text).lower()
    text = re.sub(r'\{product_purchased\}', ' ', text)
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[{}]+'.format(re.escape(string.punctuation)), ' ', text)
    text = re.sub(r'\b(please|thank you|thanks|kindly|regards|hello|hi|dear|sincerely|best)\b', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    try:
        tokens = nltk.word_tokenize(text)
    except LookupError:
        tokens = text.split()

    tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return ' '.join(tokens)


def predict_ticket(subject: str, description: str) -> tuple[str, str]:
    combined_text = preprocess_text(f'{subject} {description}')
    features = vectorizer.transform([combined_text])
    ticket_type = label_encoder_type.inverse_transform(model.predict(features))[0]
    priority = label_encoder_priority.inverse_transform(priority_model.predict(features))[0]
    return ticket_type, priority


st.set_page_config(page_title='Support Ticket Intelligence', page_icon='🎫', layout='wide')
st.title('Support Ticket Classification and Priority Prediction')
st.caption('Enter a support ticket and instantly see the predicted category and priority.')

with st.sidebar:
    st.header('Project Overview')
    st.write('This app uses the saved machine learning artifacts to classify support tickets and estimate their urgency.')
    st.markdown('### Model Performance')
    comparison_df = load_comparison_data()
    if not comparison_df.empty:
        best_type = comparison_df[comparison_df['model'].str.contains('Ticket Type')].sort_values('f1', ascending=False).iloc[0]
        best_priority = comparison_df[comparison_df['model'].str.contains('Ticket Priority')].sort_values('f1', ascending=False).iloc[0]
        st.write(f"Best ticket-type model: **{best_type['model']}**")
        st.write(f"Best priority model: **{best_priority['model']}**")
    st.markdown('---')
    st.write(load_summary_text())

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader('Prediction Demo')
    subject = st.text_input('Ticket Subject', placeholder='e.g. Login issue')
    description = st.text_area('Ticket Description', placeholder='Describe the issue in detail...')
    if st.button('Predict', type='primary'):
        if not subject.strip() or not description.strip():
            st.warning('Please enter both a subject and a description.')
        else:
            with st.spinner('Predicting ticket category and priority...'):
                ticket_type, priority = predict_ticket(subject, description)
            st.success('Prediction complete')
            st.metric('Predicted Category', ticket_type)
            st.metric('Predicted Priority', priority)

with col2:
    st.subheader('Model Accuracy Comparison')
    if comparison_df.empty:
        st.info('No comparison data found. Run the notebook first to generate the report files.')
    else:
        comparison_df = comparison_df.copy()
        comparison_df['accuracy'] = comparison_df['accuracy'].round(4)
        comparison_df['precision'] = comparison_df['precision'].round(4)
        comparison_df['recall'] = comparison_df['recall'].round(4)
        comparison_df['f1'] = comparison_df['f1'].round(4)
        st.dataframe(comparison_df[['model', 'accuracy', 'precision', 'recall', 'f1']], use_container_width=True)

        st.subheader('Best Model Summary')
        best_type = comparison_df[comparison_df['model'].str.contains('Ticket Type')].sort_values('f1', ascending=False).iloc[0]
        best_priority = comparison_df[comparison_df['model'].str.contains('Ticket Priority')].sort_values('f1', ascending=False).iloc[0]
        st.metric('Best Ticket Type Model', best_type['model'])
        st.metric('Best Ticket Type F1', f"{best_type['f1']:.4f}")
        st.metric('Best Priority Model', best_priority['model'])
        st.metric('Best Priority F1', f"{best_priority['f1']:.4f}")
