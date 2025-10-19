
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import folium
from streamlit_folium import st_folium
from geopy.geocoders import Nominatim
import warnings
warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Airbnb London Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF5A5F;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #FF5A5F;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_pipeline():
    """Carrega o pipeline treinado"""
    try:
        with open('airbnb_price_pipeline.pkl', 'rb') as f:
            pipeline = pickle.load(f)
        return pipeline
    except FileNotFoundError:
        st.error("❌ Pipeline não encontrado!")
        return None

def geocode_address(address):
    """Converte endereço em coordenadas lat/long"""
    try:
        geolocator = Nominatim(user_agent="airbnb_predictor")
        location = geolocator.geocode(address, timeout=10)
        if location:
            return location.latitude, location.longitude
        else:
            return None, None
    except Exception as e:
        st.warning(f"⚠️ Erro na geocodificação: {str(e)}")
        return None, None

def calculate_distance_from_center(lat, lon):
    """Calcula distância do centro de Londres"""
    london_center_lat, london_center_lon = 51.5080, -0.1281
    return np.sqrt((lat - london_center_lat)**2 + (lon - london_center_lon)**2)

def predict_price(features, pipeline):
    """Faz previsão de preço"""
    try:
        feature_df = pd.DataFrame([features])
        feature_df_scaled = pipeline['scaler'].transform(feature_df)
        prediction = pipeline['model'].predict(feature_df_scaled)[0]
        return max(0, prediction)
    except Exception as e:
        st.error(f"❌ Erro na previsão: {str(e)}")
        return None

def create_map(lat, lon, price, address=""):
    """Cria mapa com localização"""
    m = folium.Map(
        location=[lat, lon],
        zoom_start=13,
        tiles='OpenStreetMap'
    )
    
    folium.Marker(
        [lat, lon],
        popup=f"Preço previsto: £{price:.0f}<br>{address}",
        tooltip=f"£{price:.0f}",
        icon=folium.Icon(color='red', icon='home')
    ).add_to(m)
    
    return m

def main():
    # Título principal
    st.markdown('<h1 class="main-header">🏠 Airbnb London Price Predictor</h1>', unsafe_allow_html=True)
    st.markdown("### Preveja o preço de propriedades do Airbnb em Londres")
    
    # Carregar pipeline
    pipeline = load_pipeline()
    if pipeline is None:
        st.stop()
    
    # Sidebar para entrada de dados
    st.sidebar.header("📝 Informações da Propriedade")
    
    # Seleção de método de entrada
    input_method = st.sidebar.radio(
        "Como você quer inserir a localização?",
        ["Coordenadas (Lat/Long)", "Endereço"]
    )
    
    if input_method == "Coordenadas (Lat/Long)":
        col1, col2 = st.sidebar.columns(2)
        with col1:
            latitude = st.number_input("Latitude", value=51.5074, min_value=51.0, max_value=52.0, step=0.0001)
        with col2:
            longitude = st.number_input("Longitude", value=-0.1278, min_value=-0.5, max_value=0.5, step=0.0001)
        address = "Coordenadas inseridas"
    else:
        address_input = st.sidebar.text_input("Digite o endereço em Londres", "Tower Bridge, London")
        
        if st.sidebar.button("🔍 Buscar Coordenadas"):
            with st.spinner("Buscando coordenadas..."):
                lat, lon = geocode_address(address_input)
                if lat and lon:
                    st.sidebar.success(f"✅ Encontrado: {lat:.4f}, {lon:.4f}")
                    latitude, longitude = lat, lon
                    address = address_input
                else:
                    st.sidebar.error("❌ Endereço não encontrado!")
                    latitude, longitude = 51.5074, -0.1278
                    address = "Localização padrão"
        else:
            latitude, longitude = 51.5074, -0.1278
            address = "Localização padrão"
    
    # Outras características
    st.sidebar.subheader("🏠 Características da Propriedade")
    
    room_type = st.sidebar.selectbox(
        "Tipo de Quarto",
        ["Entire home/apt", "Private room", "Shared room"]
    )
    
    minimum_nights = st.sidebar.slider("Noites Mínimas", 1, 30, 3)
    number_of_reviews = st.sidebar.slider("Número de Reviews", 0, 1000, 50)
    reviews_per_month = st.sidebar.slider("Reviews por Mês", 0.0, 10.0, 1.0, 0.1)
    calculated_host_listings_count = st.sidebar.slider("Propriedades do Host", 1, 20, 1)
    availability_365 = st.sidebar.slider("Disponibilidade (dias/ano)", 0, 365, 200)
    number_of_reviews_ltm = st.sidebar.slider("Reviews Últimos 12 Meses", 0, 500, 20)
    
    # Seleção de bairro
    neighbourhoods = [
        "Tower Hamlets", "Islington", "Kensington and Chelsea", "Westminster",
        "Harrow", "Enfield", "Hammersmith and Fulham", "Brent", "Wandsworth",
        "Richmond upon Thames", "Newham", "Lambeth", "Barnet", "City of London"
    ]
    neighbourhood = st.sidebar.selectbox("Bairro", neighbourhoods)
    
    # Calcular features derivadas
    distance_from_center = calculate_distance_from_center(latitude, longitude)
    review_density = number_of_reviews / (minimum_nights + 1)
    host_popularity = calculated_host_listings_count * number_of_reviews
    
    # Codificar variáveis categóricas
    room_type_encoded = pipeline['room_type_encoder'].transform([room_type])[0]
    neighbourhood_encoded = pipeline['neighbourhood_encoder'].transform([neighbourhood])[0]
    
    # Preparar features para previsão
    features = {
        'latitude': latitude,
        'longitude': longitude,
        'room_type_encoded': room_type_encoded,
        'minimum_nights': minimum_nights,
        'number_of_reviews': number_of_reviews,
        'reviews_per_month': reviews_per_month,
        'calculated_host_listings_count': calculated_host_listings_count,
        'availability_365': availability_365,
        'number_of_reviews_ltm': number_of_reviews_ltm,
        'distance_from_center': distance_from_center,
        'review_density': review_density,
        'host_popularity': host_popularity,
        'neighbourhood_encoded': neighbourhood_encoded
    }
    
    # Botão de previsão
    if st.sidebar.button("🔮 Prever Preço", type="primary"):
        with st.spinner("Calculando previsão..."):
            prediction = predict_price(features, pipeline)
            
            if prediction is not None:
                # Exibir resultado
                st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                st.markdown(f"### 💰 Preço Previsto: **£{prediction:.0f}**")
                st.markdown(f"**Localização:** {address}")
                st.markdown(f"**Tipo:** {room_type}")
                st.markdown(f"**Bairro:** {neighbourhood}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Métricas adicionais
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Distância do Centro", f"{distance_from_center:.3f}°")
                
                with col2:
                    st.metric("Densidade de Reviews", f"{review_density:.1f}")
                
                with col3:
                    st.metric("Popularidade do Host", f"{host_popularity:.0f}")
                
                # Mapa
                st.subheader("📍 Localização no Mapa")
                map_obj = create_map(latitude, longitude, prediction, address)
                st_folium(map_obj, width=700, height=400)
                
                # Análise de preços por região
                st.subheader("📊 Comparação Regional")
                
                comparison_data = []
                for neigh in ["Tower Hamlets", "Islington", "Kensington and Chelsea", "Westminster"]:
                    if neigh != neighbourhood:
                        temp_features = features.copy()
                        temp_features['neighbourhood_encoded'] = pipeline['neighbourhood_encoder'].transform([neigh])[0]
                        temp_prediction = predict_price(temp_features, pipeline)
                        comparison_data.append({
                            'Bairro': neigh,
                            'Preço Previsto': f"£{temp_prediction:.0f}",
                            'Diferença': f"£{temp_prediction - prediction:+.0f}"
                        })
                
                comparison_df = pd.DataFrame(comparison_data)
                st.dataframe(comparison_df, use_container_width=True)
    
    # Informações sobre o modelo
    with st.expander("ℹ️ Sobre o Modelo"):
        st.markdown("""
        **Modelo:** Random Forest Regressor
        
        **Performance:**
        - R² (Coeficiente de Determinação): 0.43
        - MAE (Erro Médio Absoluto): £61.03
        
        **Dataset:** 13.610 propriedades do Airbnb em Londres
        
        **Desenvolvido para:** MLS4 - Machine Learning
        
        **Integrantes:**
        - Felipe Stefani Honorato | RM: 563380
        - Pedro Leal Murad | RM: 565460
        - Lucas Yuji Nakayama Hirano | RM: 563420
        - Luiz Henrique Poss | RM: 562177
        - Gabriel Tonelli Avelino dos Santos | RM: 564705
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("**Desenvolvido para o projeto de Machine Learning - MLS4**")
    st.markdown("*Previsão de preços de propriedades Airbnb em Londres*")

if __name__ == "__main__":
    main()
