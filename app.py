import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
import os
import datetime

# Set page config for premium feel
st.set_page_config(
    page_title="SoilGuard AI Advanced",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design
def local_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Inter:wght@300;400;500;600&display=swap');
        
        .stApp { 
            background: radial-gradient(circle at top left, #0e1611 0%, #080c09 100%);
            color: #d1d5db; font-family: 'Inter', sans-serif; 
        }
        header { background-color: transparent !important; }
        [data-testid="stSidebar"] { 
            background-color: rgba(14, 22, 17, 0.8) !important; 
            backdrop-filter: blur(10px);
            border-right: 1px solid rgba(52, 211, 153, 0.1); 
        }
        h1, h2, h3, h4, h5, h6 { color: #ffffff; font-family: 'Outfit', sans-serif; font-weight: 600; letter-spacing: -0.02em; }
        .highlight-green { 
            background: linear-gradient(120deg, #34d399, #10b981);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700; 
        }
        .metric-card {
            background: linear-gradient(145deg, rgba(22, 36, 26, 0.65), rgba(17, 29, 20, 0.65));
            backdrop-filter: blur(12px);
            border: 1px solid rgba(52, 211, 153, 0.15);
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
            transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
            position: relative;
            overflow: hidden;
        }
        .metric-card::before {
            content: '';
            position: absolute;
            top: 0; left: -100%; width: 50%; height: 100%;
            background: linear-gradient(to right, rgba(255,255,255,0) 0%, rgba(255,255,255,0.03) 50%, rgba(255,255,255,0) 100%);
            transform: skewX(-25deg);
            transition: all 0.75s ease;
        }
        .metric-card:hover::before {
            left: 200%;
        }
        .metric-card:hover { 
            transform: translateY(-5px); 
            border-color: rgba(52, 211, 153, 0.5); 
            box-shadow: 0 12px 40px 0 rgba(16, 185, 129, 0.2);
            background: linear-gradient(145deg, rgba(26, 46, 31, 0.8), rgba(20, 35, 23, 0.8));
        }
        .card-title { font-size: 0.9rem; color: #9ca3af; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 8px; font-weight: 600; }
        .card-value { font-size: 2.8rem; font-weight: 700; color: #ffffff; margin-bottom: 2px; font-family: 'Outfit', sans-serif; text-shadow: 0 0 20px rgba(52, 211, 153, 0.2); }
        .card-subtext { font-size: 0.85rem; color: #34d399; font-weight: 500; }
        
        .stButton>button {
            width: 100%; 
            background: linear-gradient(90deg, #10b981 0%, #059669 100%);
            color: #ffffff; border: none; border-radius: 8px; padding: 12px 24px; font-weight: 600;
            box-shadow: 0 4px 15px rgba(16, 185, 129, 0.2);
            transition: all 0.3s ease;
            text-transform: uppercase; letter-spacing: 0.05em; font-family: 'Outfit', sans-serif;
        }
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(16, 185, 129, 0.4);
            background: linear-gradient(90deg, #34d399 0%, #10b981 100%);
            color: #ffffff;
        }
        
        div[data-testid="stExpander"] {
            background-color: rgba(22, 36, 26, 0.3);
            border: 1px solid rgba(52, 211, 153, 0.1);
            border-radius: 12px;
        }
        
        .stTabs [data-baseweb="tab-list"] { gap: 24px; }
        .stTabs [data-baseweb="tab"] { color: #6b7280; font-size: 1.15rem; font-family: 'Outfit', sans-serif;}
        .stTabs [aria-selected="true"] { 
            color: #34d399 !important; 
            font-weight: 600; 
            border-bottom-color: #34d399 !important; 
        }
        
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: #0c120d; }
        ::-webkit-scrollbar-thumb { background: #1f3322; border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: #34d399; }

        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .metric-card {
            animation: fadeInUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }
        .stPlotlyChart {
            animation: fadeInUp 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }
        </style>
    """, unsafe_allow_html=True)

local_css()

def display_metric_card(title, value, subtext="", border_color="#1f3322", value_color="#ffffff"):
    st.markdown(f"""
        <div class="metric-card" style="border-bottom: 4px solid {border_color};">
            <div class="card-title">{title}</div>
            <div class="card-value" style="color: {value_color}; text-shadow: 0 0 20px {border_color}40;">{value}</div>
            <div class="card-subtext">{subtext}</div>
        </div>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'soil_model.pkl')
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

model = load_model()

# Header
st.markdown("<br>", unsafe_allow_html=True)
col_logo, col_title = st.columns([1, 15])
with col_logo:
    st.markdown("<div style='text-align: right; font-size: 4rem; filter: drop-shadow(0 0 10px rgba(52, 211, 153, 0.4)); animation: fadeInUp 0.5s ease-out forwards;'>🌱</div>", unsafe_allow_html=True)
with col_title:
    st.markdown("<h1 style='font-size: 3rem; margin-bottom: 0; animation: fadeInUp 0.6s ease-out forwards;'><span class='highlight-green'>SoilGuard AI</span> Analytics Platform</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 1.1rem; color: #9ca3af; animation: fadeInUp 0.7s ease-out forwards;'>Real-time precision agriculture dashboard with 9-parameter ML analysis.</p>", unsafe_allow_html=True)
st.markdown("<hr style='border: 1px solid rgba(52, 211, 153, 0.1); margin: 2rem 0;'>", unsafe_allow_html=True)

# Sidebar for Input
st.sidebar.markdown("### 📡 Sensor Dashboard")
st.sidebar.write("Input simulated IoT properties:")

with st.sidebar.expander("💧 Physical & Chemical", expanded=True):
    moisture = st.slider("Moisture (%)", 0.0, 100.0, 45.0, 0.1)
    ph = st.slider("pH Level", 0.0, 14.0, 6.5, 0.1)
    ec = st.slider("Elec. Conductivity (dS/m)", 0.0, 5.0, 1.2, 0.01)

with st.sidebar.expander("🌱 Primary Nutrients (NPK)", expanded=True):
    nitrogen = st.slider("Nitrogen (mg/kg)", 0.0, 150.0, 40.0, 1.0)
    phosphorus = st.slider("Phosphorus (mg/kg)", 0.0, 150.0, 30.0, 1.0)
    potassium = st.slider("Potassium (mg/kg)", 0.0, 150.0, 35.0, 1.0)

with st.sidebar.expander("🌦️ Environmental Factors", expanded=True):
    temperature = st.slider("Temperature (°C)", -10.0, 50.0, 24.0, 0.1)
    rainfall = st.slider("Recent Rainfall (mm)", 0.0, 400.0, 85.0, 1.0)
    oc = st.slider("Organic Carbon (%)", 0.0, 5.0, 2.1, 0.05)

analyze_button = st.sidebar.button("🤖 Run Advanced Analysis")

if analyze_button:
    if model is None:
        st.error("Model not found! Retrain the model first.")
    else:
        import time
        with st.spinner("Analyzing soil parameters..."):
            time.sleep(1.5) # Simulated delay for professional feel

        # Predict
        input_df = pd.DataFrame([{
            'Moisture': moisture, 'pH': ph, 'Nitrogen': nitrogen, 'Phosphorus': phosphorus,
            'Potassium': potassium, 'Temperature': temperature, 'Rainfall': rainfall,
            'Electrical_Conductivity': ec, 'Organic_Carbon': oc
        }])
        
        prediction = model.predict(input_df)[0]
        labels = {0: ("Poor", "Critical", "#ef4444", "rgba(239, 68, 68, 0.4)"), 
                  1: ("Moderate", "Warning", "#f59e0b", "rgba(245, 158, 11, 0.4)"), 
                  2: ("Good", "Optimal", "#10b981", "rgba(16, 185, 129, 0.4)")}
        health_status, risk_level, color, fill_color = labels[prediction]

        # Calculate an arbitrary 100pt index for visual flair
        index_score = int((moisture/100*10) + (10-abs(7-ph))/10*15 + min(nitrogen/100,1)*10 + 
                          min(phosphorus/100,1)*10 + min(potassium/100,1)*10 + 
                          (10-abs(25-temperature))/10*10 + min(rainfall/200,1)*10 + 
                          (2-abs(1-ec))/2*10 + min(oc/3,1)*15)
        index_score = max(0, min(100, index_score))

        tab1, tab2, tab3 = st.tabs(["📊 Real-Time Analysis", "📈 Historical Trends", "🌦️ Weather & Crop Matcher"])

        # ================= TAB 1: REAL TIME =================
        with tab1:
            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2, col_speed = st.columns([1, 1, 2])
            
            with col1: 
                display_metric_card("Soil Health", health_status, "AI Decision", border_color=color, value_color=color)
                st.markdown("<br>", unsafe_allow_html=True)
                display_metric_card("Risk Level", risk_level, "Degradation Risk", border_color=color, value_color=color)
                
            with col2: 
                display_metric_card("Microbes", "Active", f"Est via {oc}% OC", border_color="#34d399")
                st.markdown("<br>", unsafe_allow_html=True)
                display_metric_card("Index Status", f"{index_score}/100", "Composite Score")
                
            with col_speed:
                # Speedometer for Soil Index
                gauge_fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=index_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Composite Soil Index", 'font': {'size': 18, 'color': '#ffffff'}},
                    number={'font': {'color': color, 'size': 40}},
                    gauge={
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "#d1d5db"},
                        'bar': {'color': color},
                        'bgcolor': "#16241a",
                        'borderwidth': 2,
                        'bordercolor': "#1f3322",
                        'steps': [
                            {'range': [0, 33], 'color': "rgba(239, 68, 68, 0.3)"},
                            {'range': [33, 66], 'color': "rgba(245, 158, 11, 0.3)"},
                            {'range': [66, 100], 'color': "rgba(16, 185, 129, 0.3)"}],
                        'threshold': {
                            'line': {'color': "#ffffff", 'width': 4},
                            'thickness': 0.75,
                            'value': index_score}
                    }
                ))
                gauge_fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', 
                    plot_bgcolor='rgba(0,0,0,0)',
                    font={'color': "#d1d5db", 'family': "Outfit"},
                    height=260,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(gauge_fig, use_container_width=True)

            st.write("---")
            col_plot, col_recs = st.columns([1.5, 1])
            
            with col_plot:
                st.markdown("### 📊 Parameter Health Analysis")
                # Calculate simple visual health scores 0-100% for each parameter
                metrics_labels = ['Moisture', 'pH Levels', 'Nitrogen', 'Phosphorus', 'Potassium', 'Temp', 'Rainfall', 'Salinity (EC)', 'Org. Carbon']
                
                # Logic to convert raw inputs to a 0-100 "health" score for laymen
                m_score = 100 - abs(50 - moisture)*2
                ph_score = 100 - abs(7 - ph)*25
                n_score = min(100, nitrogen * 1.5)
                p_score = min(100, phosphorus * 2)
                k_score = min(100, potassium * 1.5)
                t_score = 100 - abs(24 - temperature)*3
                r_score = min(100, rainfall)
                ec_score = max(0, 100 - abs(1.2 - ec)*30)
                oc_score = min(100, oc * 30)
                
                scores = [m_score, ph_score, n_score, p_score, k_score, t_score, r_score, ec_score, oc_score]
                scores = [max(0, min(100, s)) for s in scores]
                
                # Professional radar chart for multivariate analysis
                fig = go.Figure(data=go.Scatterpolar(
                    r=scores + [scores[0]], # Close the polygon
                    theta=metrics_labels + [metrics_labels[0]],
                    fill='toself',
                    fillcolor='rgba(52, 211, 153, 0.3)',
                    line=dict(color='#34d399', width=2),
                    marker=dict(size=6, color='#10b981'),
                    hoverinfo="text",
                    text=[f"{l}: {s:.0f}%" for l, s in zip(metrics_labels, scores)] + [""]
                ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 100], color='#d1d5db', gridcolor='rgba(52, 211, 153, 0.2)', tickfont=dict(color='#9ca3af')),
                        angularaxis=dict(color='#d1d5db', gridcolor='rgba(52, 211, 153, 0.2)', tickfont=dict(size=12, family="Outfit"))
                    ),
                    showlegend=False,
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#d1d5db', family='Inter'),
                    margin=dict(l=40, r=40, t=30, b=30),
                    height=380,
                    hoverlabel=dict(bgcolor="rgba(14, 22, 17, 0.9)", font_size=14, font_family="Outfit")
                )
                st.plotly_chart(fig, use_container_width=True)

            with col_recs:
                st.markdown("### 🌿 AI Interventions")
                
                def alert_card(icon, title, desc, border_color, bg_color):
                    st.markdown(f"""
                        <div style='background:{bg_color}; border-left:4px solid {border_color}; padding:15px; border-radius:8px; margin-bottom:12px; display:flex; align-items:center; box-shadow: 0 4px 6px rgba(0,0,0,0.1); transition: transform 0.2s;' onmouseover="this.style.transform='translateX(5px)'" onmouseout="this.style.transform='translateX(0)'">
                            <div style='font-size:1.8rem; margin-right:15px; filter: drop-shadow(0 0 5px {border_color});'>{icon}</div>
                            <div>
                                <div style='color:#fff; font-weight:600; font-family:"Outfit"; letter-spacing:0.02em;'>{title}</div>
                                <div style='color:#d1d5db; font-size:0.85rem; line-height:1.4;'>{desc}</div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

                if ec > 2.0:
                    alert_card("💧", "High Salinity", "Flush soil with high-quality water, improve drainage, spread gypsum.", "#ef4444", "rgba(239, 68, 68, 0.1)")
                if oc < 1.0:
                    alert_card("🍂", "Low Carbon", "Incorporate crop residues, compost, or cover crops.", "#f59e0b", "rgba(245, 158, 11, 0.1)")
                if ph < 6.0:
                    alert_card("🧪", "Acidity Warning", "Apply agricultural lime to raise pH.", "#f59e0b", "rgba(245, 158, 11, 0.1)")
                elif ph > 7.5:
                    alert_card("🧪", "Alkalinity Warning", "Apply elemental sulfur to lower pH.", "#f59e0b", "rgba(245, 158, 11, 0.1)")
                if nitrogen < 30:
                    alert_card("⚡", "Nitrogen Deficiency", "Add Urea/Manure to boost primary nutrients.", "#f59e0b", "rgba(245, 158, 11, 0.1)")
                if health_status == "Good":
                    alert_card("✅", "Optimal Condition", "Soil chemistry is well-balanced. Minimal intervention needed.", "#10b981", "rgba(16, 185, 129, 0.1)")
                
                # Export Data (Detailed Non-Technical Report)
                st.markdown("### 📥 Generate Report")
                
                report_data = [
                    {"Metric": "Overall System Health", "Your Value": health_status, "What This Means": f"The AI has categorized your soil condition as {health_status}.", "Action Step": "-"},
                    {"Metric": "Degradation Risk", "Your Value": risk_level, "What This Means": "The risk level of impending crop distress.", "Action Step": "-"},
                    {"Metric": "Soil Quality Index", "Your Value": f"{index_score}/100", "What This Means": "A composite score mathematically calculating your farm's quality.", "Action Step": "-"},
                    {"Metric": "Moisture Level", "Your Value": f"{moisture}%", "What This Means": "How much water is currently retained in your soil.", "Action Step": "Increase irrigation" if moisture < 30 else "Normal"},
                    {"Metric": "pH (Acidity)", "Your Value": ph, "What This Means": "Checks if soil is too acidic (below 6) or too alkaline (above 7.5).", "Action Step": "Apply ag-lime" if ph < 6 else "Apply sulfur" if ph > 7.5 else "Optimal"},
                    {"Metric": "Salinity (EC)", "Your Value": f"{ec} dS/m", "What This Means": "Measures salt levels which can suffocate roots if too high.", "Action Step": "Flush with clean water" if ec > 2.0 else "Optimal"},
                    {"Metric": "Organic Carbon", "Your Value": f"{oc}%", "What This Means": "Measures the biological health and microbe quality of the soil.", "Action Step": "Add compost or crop residue" if oc < 1.0 else "Optimal"},
                    {"Metric": "Nitrogen", "Your Value": f"{nitrogen} mg/kg", "What This Means": "A primary nutrient responsible for green leaf growth.", "Action Step": "Apply Nitrogen-based fertilizer" if nitrogen < 30 else "Optimal"},
                    {"Metric": "Phosphorus", "Your Value": f"{phosphorus} mg/kg", "What This Means": "Critical for root development and crop maturation.", "Action Step": "Apply Bone Meal or Phosphate" if phosphorus < 25 else "Optimal"},
                    {"Metric": "Potassium", "Your Value": f"{potassium} mg/kg", "What This Means": "Helps in disease resistance and overall plant vigor.", "Action Step": "Apply Potash" if potassium < 30 else "Optimal"},
                ]
                
                report_df = pd.DataFrame(report_data)
                csv_data = report_df.to_csv(index=False).encode('utf-8')
                
                st.download_button(
                    label="Download Full Detailed Report (CSV)",
                    data=csv_data,
                    file_name=f"soil_comprehensive_report_{datetime.date.today()}.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        # ================= TAB 2: HISTORICAL TRENDS =================
        with tab2:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("### 📈 6-Month Soil Degradation Trend (Simulated)")
            st.write("Tracking historical trajectory leading to current sensor inputs.")
            
            # Generate mock history ending at current index
            months = ['Oct', 'Nov', 'Dec', 'Jan', 'Feb', 'Mar', 'Current']
            base_trend = [index_score + (6-i)*np.random.uniform(-5, 8) for i in range(6)] + [index_score]
            base_trend = [max(0, min(100, x)) for x in base_trend]
            
            df_history = pd.DataFrame({'Month': months, 'Soil Index': base_trend})
            
            fig_area = go.Figure()
            fig_area.add_trace(go.Scatter(
                x=df_history['Month'], y=df_history['Soil Index'],
                mode='lines+markers',
                line=dict(color='#34d399', width=3, shape='spline'),
                marker=dict(size=10, color='#10b981', line=dict(width=2, color='#0c120d')),
                fill='tozeroy',
                fillcolor='rgba(52, 211, 153, 0.15)',
                hoverinfo='x+y',
                hovertemplate="<b>%{x}</b><br>Health Index: %{y:.1f}<extra></extra>"
            ))
            fig_area.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#d1d5db', family='Inter'),
                xaxis=dict(gridcolor='rgba(52, 211, 153, 0.1)', title="", showline=True, linecolor='rgba(52, 211, 153, 0.3)'),
                yaxis=dict(gridcolor='rgba(52, 211, 153, 0.1)', title="Index Score", range=[0, 100], showline=True, linecolor='rgba(52, 211, 153, 0.3)'),
                margin=dict(l=40, r=40, t=20, b=20),
                hoverlabel=dict(bgcolor="rgba(14, 22, 17, 0.9)", font_size=14, font_family="Outfit")
            )
            st.plotly_chart(fig_area, use_container_width=True)


        # ================= TAB 3: WEATHER & CROP MATCHER =================
        with tab3:
            st.markdown("<br>", unsafe_allow_html=True)
            col_w, col_c = st.columns(2)
            
            with col_w:
                st.markdown("### 🌦️ 7-Day Microclimate Forecast")
                st.info("**Upcoming:** Heavy Rainfall Expected (45mm in next 3 days)")
                st.warning("**Smart Caution:** Do NOT apply Nitrogen fertilizers today. The expected rainfall will cause severe agricultural runoff and waste resources.")
                
                # Render mock weather blocks
                st.markdown("""
                <style>
                .weather-card {
                    flex: 1; text-align:center; background: rgba(22, 36, 26, 0.5); 
                    backdrop-filter: blur(5px); padding:20px 10px; 
                    border-radius:12px; border:1px solid rgba(52, 211, 153, 0.15); 
                    box-shadow: 0 4px 15px rgba(0,0,0,0.1); transition: transform 0.3s ease, border-color 0.3s ease;
                }
                .weather-card:hover {
                    transform: translateY(-5px);
                    border-color: rgba(52, 211, 153, 0.4);
                }
                .weather-day { color: #9ca3af; font-size: 0.9rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; }
                .weather-icon { font-size: 2.5rem; margin: 10px 0; filter: drop-shadow(0 0 8px rgba(255,255,255,0.2)); }
                .weather-temp { font-size: 1.3rem; font-weight: 700; color: #fff; font-family: 'Outfit', sans-serif;}
                </style>
                <div style="display:flex; justify-content:space-between; margin-top:20px; gap: 15px;">
                    <div class="weather-card">
                        <div class="weather-day">Today</div><div class="weather-icon">⛈️</div><div class="weather-temp">22°C</div>
                    </div>
                    <div class="weather-card">
                        <div class="weather-day">Tomorrow</div><div class="weather-icon">🌧️</div><div class="weather-temp">20°C</div>
                    </div>
                    <div class="weather-card">
                        <div class="weather-day">Day 3</div><div class="weather-icon">☁️</div><div class="weather-temp">24°C</div>
                    </div>
                    <div class="weather-card">
                        <div class="weather-day">Day 4</div><div class="weather-icon">☀️</div><div class="weather-temp">28°C</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col_c:
                st.markdown("### 🌾 Target Crop Matcher")
                st.write("Algorithm scoring based on NPK, pH, and Salinity bounds.")
                
                # Dummy matching logic
                wheat_match = int(100 - abs(6.5 - ph)*10 - abs(40 - nitrogen)*0.5)
                coffee_match = int(100 - abs(5.5 - ph)*12 - abs(60 - nitrogen)*0.5)
                cotton_match = int(100 - abs(7.0 - ph)*10 - abs(2.0 - ec)*15)
                
                def premium_progress(crop_name, emoji, match_percent):
                    match_percent = max(0, min(100, match_percent))
                    bar_color = "#10b981" if match_percent > 75 else "#f59e0b" if match_percent > 40 else "#ef4444"
                    return f"""
                    <div style='margin-bottom:15px; padding: 15px; background: rgba(22, 36, 26, 0.5); border-radius: 12px; border: 1px solid rgba(52,211,153,0.15); box-shadow: 0 4px 10px rgba(0,0,0,0.1);'>
                        <div style='display:flex; justify-content:space-between; margin-bottom: 8px;'>
                            <span style='font-weight:600; font-family:"Outfit"; color:#fff; font-size:1.1rem;'>{emoji} {crop_name}</span>
                            <span style='color:{bar_color}; font-weight:700; font-family:"Outfit";'>{match_percent}% Match</span>
                        </div>
                        <div style='width:100%; background-color:rgba(255,255,255,0.05); border-radius:6px; height:8px; overflow:hidden;'>
                            <div style='width:{match_percent}%; background:{bar_color}; height:100%; box-shadow: 0 0 10px {bar_color}; border-radius:6px; transition: width 1s cubic-bezier(0.4, 0, 0.2, 1);'></div>
                        </div>
                    </div>
                    """
                
                st.markdown(premium_progress("Wheat", "🌾", wheat_match), unsafe_allow_html=True)
                st.markdown(premium_progress("Cotton", "🌿", cotton_match), unsafe_allow_html=True)
                st.markdown(premium_progress("Premium Coffee", "☕", coffee_match), unsafe_allow_html=True)

else:
    st.info("👈 Adjust the expanded sensor parameters in the sidebar and click 'Run Advanced Analysis'.")
    st.markdown("<br><br><br><h2 style='text-align:center; color:#34d399;'>Awaiting Sensor Telemetry...</h2>", unsafe_allow_html=True)
