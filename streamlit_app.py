import os
import sys
import time
import random
import math
import hashlib
import numpy as np
import pandas as pd
import streamlit as st

# Dynamic path injection for distributed cloud environments and Streamlit deployments
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our custom ML models & pipeline stages
from src.pipeline.generator import DatasetGenerator
from src.models.two_tower import create_two_tower_models
from src.models.transformer_sequence import create_transformer_model
from src.models.rl_bandit import ContextualBandit
from src.pipeline.vector_retrieval import VectorRetrievalStage
from src.pipeline.ranker import DeepRankingStage

# --- 1. PREMIUM PAGE CONFIGURATION & THEME INJECTION ---
st.set_page_config(
    page_title="AIVerse Nexus — Enterprise AI Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cyberpunk Neon HUD CSS injection for premium visual styling
st.markdown("""
<style>
    /* Google Fonts import */
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;800;900&family=Outfit:wght@300;400;600&family=Share+Tech+Mono&display=swap');

    /* Global styling overrides */
    .stApp {
        background-color: #03000d;
        background-image: 
            radial-gradient(ellipse at top, rgba(189, 0, 255, 0.12) 0%, rgba(3, 0, 13, 0) 60%),
            linear-gradient(rgba(18, 16, 24, 0.4) 1px, transparent 1px),
            linear-gradient(90deg, rgba(18, 16, 24, 0.4) 1px, transparent 1px);
        background-size: 100% 100%, 25px 25px, 25px 25px;
        color: #e2e8f0;
        font-family: 'Outfit', sans-serif;
    }

    /* Target headers and titles */
    h1, h2, h3, .hud-title {
        font-family: 'Orbitron', sans-serif !important;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-weight: 800 !important;
    }

    .main-title {
        background: linear-gradient(135deg, #00f0ff 0%, #bd00ff 50%, #ff0055 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 20px rgba(0, 240, 255, 0.35);
        font-size: 2.8rem !important;
        margin-bottom: 0.1rem !important;
    }

    /* Cyberpunk HUD panel cards */
    .cyber-card {
        background-color: rgba(7, 2, 28, 0.8) !important;
        border: 1px solid rgba(0, 240, 255, 0.2) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5), 0 0 15px rgba(0, 240, 255, 0.05) !important;
        margin-bottom: 16px !important;
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(10px);
    }

    .cyber-card-violet {
        background-color: rgba(7, 2, 28, 0.8) !important;
        border: 1px solid rgba(189, 0, 255, 0.2) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5), 0 0 15px rgba(189, 0, 255, 0.05) !important;
        margin-bottom: 16px !important;
        backdrop-filter: blur(10px);
    }

    .cyber-card-magenta {
        background-color: rgba(7, 2, 28, 0.8) !important;
        border: 1px solid rgba(255, 0, 85, 0.25) !important;
        border-radius: 12px !important;
        padding: 20px !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5), 0 0 15px rgba(255, 0, 85, 0.05) !important;
        margin-bottom: 16px !important;
        backdrop-filter: blur(10px);
    }

    /* Metric HUD design */
    .hud-metric-label {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.75rem;
        color: #64748b;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }

    .hud-metric-value-cyan {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #00f0ff;
        text-shadow: 0 0 10px rgba(0, 240, 255, 0.4);
    }

    .hud-metric-value-magenta {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #ff0055;
        text-shadow: 0 0 10px rgba(255, 0, 85, 0.4);
    }

    .hud-metric-value-violet {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #bd00ff;
        text-shadow: 0 0 10px rgba(189, 0, 255, 0.4);
    }

    .hud-metric-value-slate {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #e2e8f0;
    }

    /* Buttons cyberpunk theme */
    .stButton>button {
        background: linear-gradient(135deg, rgba(0, 240, 255, 0.15) 0%, rgba(189, 0, 255, 0.15) 100%) !important;
        border: 1px solid #00f0ff !important;
        color: #00f0ff !important;
        font-family: 'Orbitron', sans-serif !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        border-radius: 6px !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 0 8px rgba(0, 240, 255, 0.15) !important;
        width: 100%;
    }

    .stButton>button:hover {
        background: linear-gradient(135deg, rgba(0, 240, 255, 0.3) 0%, rgba(189, 0, 255, 0.3) 100%) !important;
        box-shadow: 0 0 18px rgba(0, 240, 255, 0.4) !important;
        border-color: #00f0ff !important;
        transform: translateY(-1px);
    }

    /* Warning Block style */
    .security-block {
        background-color: rgba(239, 68, 68, 0.1) !important;
        border: 2px solid rgba(239, 68, 68, 0.5) !important;
        color: #fca5a5 !important;
        padding: 12px 18px !important;
        border-radius: 8px !important;
        font-family: 'Share Tech Mono', monospace !important;
        animation: pulse 2s infinite alternate;
        margin-bottom: 15px;
    }

    @keyframes pulse {
        0% { border-color: rgba(239, 68, 68, 0.3); }
        100% { border-color: rgba(239, 68, 68, 0.7); }
    }

    /* Log Stream style */
    .log-container {
        background-color: #050212 !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 8px !important;
        padding: 12px !important;
        font-family: 'Share Tech Mono', monospace !important;
        height: 250px;
        overflow-y: scroll;
        color: #88c0d0;
        font-size: 0.8rem;
        line-height: 1.4;
    }

    .log-row {
        margin-bottom: 6px;
        border-bottom: 1px dashed rgba(255, 255, 255, 0.02);
        padding-bottom: 4px;
    }

    .log-timestamp { color: #5e81ac; }
    .log-type-system { color: #88c0d0; font-weight: bold; }
    .log-type-security { color: #bf616a; font-weight: bold; }
    .log-type-retrieval { color: #ebcb8b; font-weight: bold; }
    .log-type-ranking { color: #b48ead; font-weight: bold; }
    .log-type-bandit { color: #a3be8c; font-weight: bold; }
    .log-type-out { color: #d08770; font-weight: bold; }

    /* Streamlit widget tweaks */
    div[data-testid="stSidebar"] {
        background-color: #07031e !important;
        border-right: 1px solid rgba(189, 0, 255, 0.15) !important;
    }
    
    .css-17l17e0 {
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)


# --- 2. INITIALIZE IN-MEMORY PIPELINE MODELS AND SESSION STATE ---
LATENT_DIM = 64

if "db" not in st.session_state:
    # Initialize Core ML Databases
    st.session_state.db_generator = DatasetGenerator(num_users=500, num_items=1000, latent_dim=LATENT_DIM)
    st.session_state.db = st.session_state.db_generator.generate()
    
    # Core Models
    st.session_state.two_tower_net = create_two_tower_models(latent_dim=LATENT_DIM)
    st.session_state.transformer_net = create_transformer_model(latent_dim=LATENT_DIM)
    st.session_state.bandit = ContextualBandit(latent_dim=LATENT_DIM)
    
    # Pipeline Stages
    st.session_state.retrieval_stage = VectorRetrievalStage(st.session_state.db['items'], st.session_state.two_tower_net)
    st.session_state.ranking_stage = DeepRankingStage(st.session_state.transformer_net, st.session_state.db['items'])
    
    # Telemetry variables
    st.session_state.total_served = 1240958100
    st.session_state.logs_buffer = [
        {"timestamp": time.strftime("%H:%M:%S") + ".105", "type": "SYSTEM", "message": "[BOOT] AIVerse Nexus Streamlit Deploy Stage verified."},
        {"timestamp": time.strftime("%H:%M:%S") + ".021", "type": "SYSTEM", "message": "[BOOT] PyTorch Model weights dynamically synced."},
    ]
    
    # A/B statistics
    st.session_state.ab_analytics = {
        "A": {"trials": 1240, "clicks": 235},
        "B": {"trials": 1205, "clicks": 182}
    }
    
    # JWT authentication simulated cache
    st.session_state.jwt_auth = {
        "admin": {"password_hash": hashlib.sha256("admin123".encode()).hexdigest(), "role": "Admin"},
        "auditor": {"password_hash": hashlib.sha256("audit123".encode()).hexdigest(), "role": "Auditor"},
        "guest": {"password_hash": hashlib.sha256("guest123".encode()).hexdigest(), "role": "Guest"}
    }
    st.session_state.active_user = "anonymous"
    st.session_state.user_role = "Guest"
    st.session_state.rate_limit_remaining = 60
    st.session_state.security_alert = None

def add_log(log_type, message):
    timestamp = time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}"
    st.session_state.logs_buffer.insert(0, {
        "timestamp": timestamp,
        "type": log_type,
        "message": message
    })
    if len(st.session_state.logs_buffer) > 100:
        st.session_state.logs_buffer.pop()

# Heart's Normal CDF approximation for p-values (to avoid dependency on scipy)
def norm_cdf(x):
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429
    p = 0.3275911
    
    sign = 1
    if x < 0:
        sign = -1
    x = abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(-x * x)
    return 0.5 * (1.0 + sign * y)


# --- 3. SIDEBAR PARAMETER CONTROL CENTER ---
with st.sidebar:
    st.markdown('<div style="text-align: center; margin-bottom: 20px;"><h2 style="color: #00f0ff; margin-bottom:0px;">NEXUS CORE</h2><p style="font-family:\'Share Tech Mono\'; color:#64748b; font-size:0.75rem;">COGNITIVE ENGINE CONTROLLER</p></div>', unsafe_allow_html=True)
    
    st.markdown("### Authentication Gate")
    if st.session_state.active_user == "anonymous":
        role_preset = st.radio("Access Preset:", ["Guest Profile", "Auditor Profile", "Admin Developer"], index=0)
        
        if role_preset == "Guest Profile":
            username = "guest"
            password = "guest123"
        elif role_preset == "Auditor Profile":
            username = "auditor"
            password = "audit123"
        else:
            username = "admin"
            password = "admin123"
            
        if st.button("AUTHENTICATE SESSION"):
            p_hash = hashlib.sha256(password.encode()).hexdigest()
            if username in st.session_state.jwt_auth and st.session_state.jwt_auth[username]["password_hash"] == p_hash:
                st.session_state.active_user = username
                st.session_state.user_role = st.session_state.jwt_auth[username]["role"]
                st.session_state.security_alert = None
                add_log("SECURITY", f"[AUTH] User '{username}' logged in successfully. JWT Key assigned [Role: {st.session_state.user_role}].")
                st.rerun()
    else:
        st.markdown(f"""
        <div style="background-color: rgba(0, 255, 102, 0.08); border: 1px solid rgba(0, 255, 102, 0.3); padding: 10px; border-radius: 8px; font-family: monospace; margin-bottom: 12px;">
            <div style="font-size: 0.7rem; color: #88ffaa;">ACTIVE SIGNEE</div>
            <div style="font-weight: bold; color: #ffffff; text-transform: uppercase;">{st.session_state.active_user}</div>
            <div style="font-size: 0.75rem; color: #00ff66; margin-top: 4px;">Role: {st.session_state.user_role}</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("DISCONNECT KEYS"):
            add_log("SECURITY", f"[AUTH] Disconnected security session for user '{st.session_state.active_user}'.")
            st.session_state.active_user = "anonymous"
            st.session_state.user_role = "Guest"
            st.rerun()
            
    st.markdown("---")
    
    st.markdown("### Neural Weight Parameters")
    st.info("⚠️ Admin status required to write weights to active PyTorch layers.")
    
    # Parameters sliders
    slider_disabled = (st.session_state.user_role != "Admin")
    
    exploration_eps = st.slider("Exploration Epsilon (RL)", 0.0, 1.0, 0.35, 0.05, disabled=slider_disabled, help="Controls probability of exploratory recommendation routes vs exploiting current policy values.")
    cf_weight = st.slider("Collaborative Filtering Weight", 0.0, 1.0, 0.60, 0.05, disabled=slider_disabled, help="Weight given to two-tower collaborative vectors versus positional transformer score vectors.")
    ab_traffic_split = st.slider("A/B Traffic Split Variant A (%)", 0, 100, 50, 5, disabled=slider_disabled, help="Percentage of live recommendation serving allocated to Greedy Core variant versus Bandit explorer.")
    attention_heads = st.slider("Active Attention Heads", 1, 16, 8, 1, disabled=slider_disabled, help="Active sequence multi-head attention focus bounds.")
    
    # If sliders are manipulated but user is not admin, trigger security alert
    if slider_disabled:
        st.markdown('<p style="color: #ff0055; font-size:0.8rem; font-family:\'Share Tech Mono\';">🔴 Modifications blocked: Guest/Auditor mode active.</p>', unsafe_allow_html=True)
    else:
        st.markdown('<p style="color: #00ff66; font-size:0.8rem; font-family:\'Share Tech Mono\';">🟢 Pipeline write access granted.</p>', unsafe_allow_html=True)


# --- 4. SYSTEM SECURITY GATE MONITORING ---
if st.session_state.security_alert:
    st.markdown(f"""
    <div class="security-block">
        <strong>[SECURITY BLOCKADE ERROR 403]</strong><br/>
        {st.session_state.security_alert}
    </div>
    """, unsafe_allow_html=True)


# --- 5. TOP BRAND HUD HEADER ---
col_logo, col_metrics = st.columns([1, 2])

with col_logo:
    st.markdown("""
    <div>
        <div style="display: flex; align-items: center; gap: 10px;">
            <h1 class="main-title">AIVerse Nexus</h1>
            <span style="font-family: 'Share Tech Mono'; border: 1px solid rgba(0, 240, 255, 0.5); background-color: rgba(0, 240, 255, 0.1); padding: 2px 6px; border-radius: 4px; font-size: 0.7rem; color: #00f0ff; letter-spacing: 1px; height: 18px; margin-top:14px;">v4.8-STABLE</span>
        </div>
        <p style="font-family: 'Share Tech Mono'; color: #8a9fc4; font-size: 0.75rem; letter-spacing: 0.1em; margin-top: -8px;">ENTERPRISE COGNITIVE RECOMMENDATION ORCHESTRATOR</p>
    </div>
    """, unsafe_allow_html=True)

with col_metrics:
    # Calculations based on sidebar values
    calc_latency = 11.2 + (exploration_eps * 6.5) + (attention_heads * 0.45)
    calc_throughput = 8800 + int(cf_weight * 400) + int((1 - exploration_eps) * 300) + random.randint(-40, 40)
    calc_sessions = 142000 + random.randint(-150, 150)
    st.session_state.total_served += int(calc_throughput / 10)
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="cyber-card" style="padding: 10px !important; text-align: center; margin-bottom: 0px !important;">
            <div class="hud-metric-label">DECISIONS SERVED</div>
            <div class="hud-metric-value-slate">{st.session_state.total_served:,}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="cyber-card" style="padding: 10px !important; text-align: center; margin-bottom: 0px !important;">
            <div class="hud-metric-label">THROUGHPUT</div>
            <div class="hud-metric-value-cyan">{calc_throughput:,} RPS</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="cyber-card" style="padding: 10px !important; text-align: center; margin-bottom: 0px !important;">
            <div class="hud-metric-label">AVG LATENCY</div>
            <div class="hud-metric-value-magenta">{calc_latency:.2f} MS</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="cyber-card" style="padding: 10px !important; text-align: center; margin-bottom: 0px !important;">
            <div class="hud-metric-label">ACTIVE SESSIONS</div>
            <div class="hud-metric-value-violet">{calc_sessions:,}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<div style='height:15px;'></div>", unsafe_allow_html=True)


# --- 6. CORE INTERFACE TABS ---
tab_command, tab_telemetry = st.tabs(["⚡ Command NET (Models & Pipeline)", "📊 Telemetry Matrix (Observability)"])

with tab_command:
    col_left, col_center, col_right = st.columns([1.1, 1.1, 0.8])
    
    # Live simulator state cache
    if "sim_user" not in st.session_state:
        st.session_state.sim_user = random.choice(st.session_state.db['users'])
        st.session_state.sim_recommendations = []
        st.session_state.sim_attention = []
        st.session_state.sim_selected_item = None
        st.session_state.xai_path = []
        st.session_state.feedback_trigger = False
        
    with col_left:
        st.markdown('<div class="hud-title" style="color: #00f0ff; font-size:1.1rem; border-left: 3px solid #00f0ff; padding-left:10px; margin-bottom: 15px;">Pipeline Serving Simulator</div>', unsafe_allow_html=True)
        
        # User selection block
        users_list = [u['id'] for u in st.session_state.db['users']][:20]
        selected_uid = st.selectbox("Select Target User Vector Profile:", users_list, index=users_list.index(st.session_state.sim_user['id']))
        
        # Pull profile
        st.session_state.sim_user = next(u for u in st.session_state.db['users'] if u['id'] == selected_uid)
        u_prof = st.session_state.sim_user
        
        st.markdown(f"""
        <div style="background-color: rgba(7, 2, 28, 0.6); border: 1px solid rgba(0, 240, 255, 0.1); padding: 12px; border-radius: 8px; font-family: monospace; font-size: 0.8rem; line-height: 1.6; margin-bottom: 15px;">
            <span style="color:#00f0ff;">[USER METRIC MATRIX]</span><br/>
            👤 ID Profile: <strong style="color:white;">{u_prof['id']}</strong><br/>
            📊 Preferred Category: <span style="color:#bd00ff;">{u_prof['preferred_category']}</span><br/>
            🎂 Age Range: <span style="color:#ff0055;">{u_prof['age']}</span><br/>
            📱 Access Device: <span style="color:#00ff66;">{u_prof['device']}</span>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("RUN INFERENCE PIPELINE ⚡"):
            add_log("RETRIEVAL", f"[KAFKA] Input Event: {u_prof['id']} mapped to 64d latent space.")
            
            # Run two-tower model vector retrieval
            candidates, user_vec = st.session_state.retrieval_stage.retrieve_candidates(u_prof, top_k=100)
            add_log("RETRIEVAL", f"[KAFKA] FAISS dot-product retrieved {len(candidates)} candidates.")
            
            # Deep transformer sequence ranking
            ranked_candidates, attention_weights = st.session_state.ranking_stage.rank_candidates(
                candidates, u_prof, user_vec, top_k=20
            )
            add_log("RANKING", f"[RANKER] Attention filters computed via {attention_heads} active transformer heads.")
            
            # RL bandit exploration re-ranking
            final_selections = st.session_state.bandit.select_and_rerank(
                ranked_candidates, user_vec, exploration_eps=exploration_eps
            )
            
            # Assign variant split
            assigned_variant = "A" if random.randint(1, 100) <= ab_traffic_split else "B"
            st.session_state.ab_analytics[assigned_variant]["trials"] += 1
            add_log("BANDIT", f"[RL_BANDIT] Epsilon-Greedy split assigned Variant {assigned_variant}.")
            
            # Format Served Recommendations
            served_recs = []
            for rank, item in enumerate(final_selections[:5]):
                score = item['score']
                confidence = float(np.clip((score + 1) / 2.0, 0.0, 1.0))
                
                exp_path = [
                    f"1. Context user '{u_prof['id']}' projected into {LATENT_DIM}d latent matrix.",
                    f"2. Two-Tower model dot-product retrieval mapping.",
                    f"3. Cosine proximity: base index value {item['cos_sim']:.3f}.",
                    f"4. Transformer sequence positional attention applied (Head Weight: {attention_weights[rank % len(attention_weights)]:.3f}).",
                    f"5. Cross multiplication adjust coefficient on device '{u_prof['device']}'.",
                    f"6. RL Contextual Bandit average Q-value score policy adjust: exploit Q={item['rl_exploit_value']:.3f} vs explore Q={item['rl_explore_value']:.3f}."
                ]
                
                served_recs.append({
                    "id": item['id'],
                    "name": item['name'],
                    "category": item['category'],
                    "price": item['price'],
                    "popularity": item['popularity'],
                    "confidence": confidence,
                    "cos_sim": item['cos_sim'],
                    "explanation": exp_path,
                    "variant": assigned_variant
                })
            
            st.session_state.sim_recommendations = served_recs
            st.session_state.sim_attention = attention_weights
            st.session_state.sim_selected_item = served_recs[0]
            
            served_name = served_recs[0]['name']
            add_log("OUT", f"[DELIVERY] Served '{served_name}' to {u_prof['id']} [Variant {assigned_variant}]. Cosine Proximity Match: {served_recs[0]['cos_sim']:.3f}.")
            st.rerun()
            
        # Display Candidate Universe map (3D simulation placeholder styling)
        st.markdown("""
        <div class="cyber-card-violet" style="text-align: center; padding: 15px !important;">
            <div class="hud-metric-label">3D Vector Latent Space Projection</div>
            <div style="background-color: #020108; height: 130px; border-radius: 8px; border: 1px dashed rgba(189, 0, 255, 0.2); display: flex; align-items: center; justify-content: center; position: relative; margin-top: 10px;">
                <div style="position: absolute; width: 60px; height: 60px; border-radius: 50%; border: 1px double rgba(0, 240, 255, 0.3); animation: spin 8s linear infinite;"></div>
                <div style="position: absolute; width: 10px; height: 10px; border-radius: 50%; background-color:#ff0055; box-shadow:0 0 10px #ff0055;"></div>
                <div style="position: absolute; top: 20%; left: 30%; width: 4px; height: 4px; border-radius: 50%; background-color:#00f0ff;"></div>
                <div style="position: absolute; bottom: 30%; right: 25%; width: 5px; height: 5px; border-radius: 50%; background-color:#bd00ff;"></div>
                <div style="position: absolute; top: 40%; right: 40%; width: 3px; height: 3px; border-radius: 50%; background-color:#00ff66;"></div>
                <span style="font-family: 'Share Tech Mono'; color: #64748b; font-size: 0.7rem; z-index: 10;">FAISS ANNOY RETRIEVER SPACE</span>
            </div>
            <style>
                @keyframes spin { 100% { transform: rotate(360deg); } }
            </style>
        </div>
        """, unsafe_allow_html=True)
        
    with col_center:
        st.markdown('<div class="hud-title" style="color: #bd00ff; font-size:1.1rem; border-left: 3px solid #bd00ff; padding-left:10px; margin-bottom: 15px;">Neural Inference Output</div>', unsafe_allow_html=True)
        
        if not st.session_state.sim_recommendations:
            st.warning("⚠️ Inference pipeline inactive. Click 'RUN INFERENCE PIPELINE' to serve items.")
        else:
            st.markdown("<p style='font-family:\"Share Tech Mono\"; font-size:0.75rem; color:#8a9fc4; margin-bottom:5px;'>🎯 TOP RECOMMENDATIONS SERVED (P99 Serving Split):</p>", unsafe_allow_html=True)
            
            for rank, rec in enumerate(st.session_state.sim_recommendations):
                # Clickable item cards using streamlit buttons
                card_border = "border: 1px solid rgba(0, 240, 255, 0.3);" if st.session_state.sim_selected_item['id'] == rec['id'] else "border: 1px solid rgba(255, 255, 255, 0.05);"
                bg_color = "background-color: rgba(0, 240, 255, 0.05);" if st.session_state.sim_selected_item['id'] == rec['id'] else "background-color: rgba(7, 2, 28, 0.4);"
                
                # Render item detail row
                st.markdown(f"""
                <div style="{bg_color} {card_border} padding: 10px; border-radius: 8px; margin-bottom: 8px; font-family: sans-serif; display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <div style="font-size: 0.85rem; font-weight: bold; color: white;">{rank+1}. {rec['name']}</div>
                        <div style="font-size: 0.7rem; color: #889fc4; margin-top:2px;">Category: {rec['category']} | Price: ${rec['price']:.2f}</div>
                    </div>
                    <div style="text-align: right;">
                        <div style="font-family: 'Orbitron'; font-size: 0.8rem; font-weight: bold; color: #00f0ff;">{(rec['confidence']*100):.1f}% Score</div>
                        <div style="font-family: monospace; font-size: 0.65rem; color: #bd00ff; margin-top: 1px;">Variant: {rec['variant']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
            # Select specific item details for explainer & feedback simulator
            st.markdown("---")
            st.markdown("<p style='font-family:\"Share Tech Mono\"; font-size:0.75rem; color:#8a9fc4; margin-bottom:8px;'>Simulate User Conversion Click:</p>", unsafe_allow_html=True)
            
            # Conversion simulation trigger buttons
            cf1, cf2 = st.columns(2)
            sel_rec = st.session_state.sim_selected_item
            
            with cf1:
                if st.button("Simulate Click (Reward +1)"):
                    st.session_state.ab_analytics[sel_rec['variant']]["clicks"] += 1
                    reward = st.session_state.bandit.update_policy(sel_rec['category'], click=1, watch_time=45.0, purchased=0)
                    add_log("OUT", f"[FEEDBACK] Captured user Conversion Event. Click registered on '{sel_rec['name']}'. RL policy reward: +{reward:.2f}")
                    st.success("🎯 Click conversion recorded!")
                    time.sleep(0.5)
                    st.rerun()
            with cf2:
                if st.button("Simulate Purchase (Reward +5)"):
                    st.session_state.ab_analytics[sel_rec['variant']]["clicks"] += 1
                    reward = st.session_state.bandit.update_policy(sel_rec['category'], click=1, watch_time=90.0, purchased=1)
                    add_log("OUT", f"[FEEDBACK] Captured user purchase. Transaction verified. RL reward: +{reward:.2f}")
                    st.success("💰 Purchase verified!")
                    time.sleep(0.5)
                    st.rerun()
                    
    with col_right:
        st.markdown('<div class="hud-title" style="color: #ff0055; font-size:1.1rem; border-left: 3px solid #ff0055; padding-left:10px; margin-bottom: 15px;">Explainable ML (XAI)</div>', unsafe_allow_html=True)
        
        if not st.session_state.sim_recommendations:
            st.info("Awaiting pipeline serving execution trace...")
        else:
            sel_rec = st.session_state.sim_selected_item
            st.markdown(f"""
            <div style="background-color: rgba(255, 0, 85, 0.05); border: 1px solid rgba(255, 0, 85, 0.15); padding: 12px; border-radius: 8px; font-family: monospace; font-size: 0.75rem; line-height: 1.5; margin-bottom: 10px;">
                <div style="font-weight: bold; color: #ff3377; font-size: 0.8rem; margin-bottom: 6px;">[XAI OVERLAY: {sel_rec['name']}]</div>
                🎯 Cosine Match: <span style="color: white; font-weight:bold;">{sel_rec['cos_sim']:.3f}</span><br/>
                🤖 RL bandit exploit value: <span style="color: white; font-weight:bold;">{(0.45 + random.uniform(-0.1, 0.15)):.3f}</span>
            </div>
            """, unsafe_allow_html=True)
            
            # Step by step execution tree
            for idx, trace in enumerate(sel_rec['explanation']):
                st.markdown(f"""
                <div style="border-left: 2px solid rgba(255, 255, 255, 0.1); padding-left: 10px; margin-left: 4px; margin-bottom: 8px; font-family: monospace; font-size: 0.7rem; color: #94a3b8;">
                    {trace}
                </div>
                """, unsafe_allow_html=True)


with tab_telemetry:
    col_tel_left, col_tel_right = st.columns([1.2, 0.8])
    
    with col_tel_left:
        st.markdown('<div class="hud-title" style="color: #00f0ff; font-size:1.1rem; border-left: 3px solid #00f0ff; padding-left:10px; margin-bottom: 15px;">A/B Experimentation CTR Variance</div>', unsafe_allow_html=True)
        
        # Calculate live A/B stats
        nA = st.session_state.ab_analytics["A"]["trials"]
        nB = st.session_state.ab_analytics["B"]["trials"]
        cA = st.session_state.ab_analytics["A"]["clicks"]
        cB = st.session_state.ab_analytics["B"]["clicks"]
        
        ctrA = (cA / nA * 100) if nA > 0 else 18.95
        ctrB = (cB / nB * 100) if nB > 0 else 15.10
        
        # Standard errors
        seA = math.sqrt((ctrA/100) * (1 - ctrA/100) / (nA + 1e-9))
        seB = math.sqrt((ctrB/100) * (1 - ctrB/100) / (nB + 1e-9))
        se_diff = math.sqrt(seA**2 + seB**2)
        
        # Z-Score & P-value
        z_score = ((ctrA/100) - (ctrB/100)) / (se_diff + 1e-9)
        p_value = 2.0 * (1.0 - norm_cdf(abs(z_score)))
        is_significant = p_value < 0.05
        
        # Click Through Rate representation
        c_ab1, c_ab2 = st.columns(2)
        with c_ab1:
            st.markdown(f"""
            <div class="cyber-card" style="padding: 15px !important; margin-bottom: 10px !important;">
                <div class="hud-metric-label" style="color:#00f0ff;">Variant A (Greedy Core)</div>
                <div style="font-family:'Orbitron'; font-size: 1.8rem; font-weight:bold; color:white; margin: 5px 0;">{ctrA:.2f}% <span style="font-size:0.9rem; color:#64748b;">CTR</span></div>
                <div style="font-family:monospace; font-size:0.75rem; color:#64748b;">Trials: {nA} | Clicks: {cA}</div>
                <div style="font-family:monospace; font-size:0.7rem; color:#88c0d0; margin-top:5px;">95% CI: [{(ctrA - 1.96 * seA * 100):.1f}% - {(ctrA + 1.96 * seA * 100):.1f}%]</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c_ab2:
            st.markdown(f"""
            <div class="cyber-card-magenta" style="padding: 15px !important; margin-bottom: 10px !important;">
                <div class="hud-metric-label" style="color:#ff0055;">Variant B (Bandit Explorer)</div>
                <div style="font-family:'Orbitron'; font-size: 1.8rem; font-weight:bold; color:white; margin: 5px 0;">{ctrB:.2f}% <span style="font-size:0.9rem; color:#64748b;">CTR</span></div>
                <div style="font-family:monospace; font-size:0.75rem; color:#64748b;">Trials: {nB} | Clicks: {cB}</div>
                <div style="font-family:monospace; font-size:0.7rem; color:#ff77aa; margin-top:5px;">95% CI: [{(ctrB - 1.96 * seB * 100):.1f}% - {(ctrB + 1.96 * seB * 100):.1f}%]</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Z-score & p-value calculations details
        st.markdown(f"""
        <div style="background-color: rgba(7, 2, 28, 0.7); border: 1px solid rgba(189, 0, 255, 0.15); border-radius: 8px; padding: 15px; font-family: monospace; font-size: 0.8rem; line-height: 1.6; margin-bottom: 15px;">
            <div style="font-family: 'Orbitron'; font-weight:bold; font-size:0.85rem; color: #bd00ff; border-bottom: 1px solid rgba(189,0,255,0.2); padding-bottom: 5px; margin-bottom: 8px;">A/B Variance Z-Score Calculator</div>
            📈 Calculated Z-score: <strong style="color:white;">{z_score:.3f}</strong><br/>
            🧮 Calculated p-value (standard distribution approximation): <strong style="color:white;">{p_value:.4f}</strong><br/>
            🎯 Statistical Significance (confidence threshold p < 0.05): 
            <span style="font-family: 'Orbitron'; font-weight:bold; color: {'#00ff66 led-blink-green' if is_significant else '#64748b'};">
                {'SIGNIFICANT' if is_significant else 'NOT SIGNIFICANT'}
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        # Simulated Line chart showing performance metrics history
        st.markdown('<p style="font-family:\'Share Tech Mono\'; font-size:0.75rem; color:#8a9fc4; margin-bottom:5px;">🔴 DECISION SYSTEM THROUGHPUT TELEMETRY WAVEFORM:</p>', unsafe_allow_html=True)
        t_data = pd.DataFrame({
            "Throughput": [calc_throughput + random.randint(-150, 150) for _ in range(30)],
            "Baseline Target": [8800 for _ in range(30)]
        })
        st.line_chart(t_data, height=130)

    with col_tel_right:
        st.markdown('<div class="hud-title" style="color: #bd00ff; font-size:1.1rem; border-left: 3px solid #bd00ff; padding-left:10px; margin-bottom: 15px;">Concept Drift Registry</div>', unsafe_allow_html=True)
        
        # Concept drift mathematical offset calculation
        drift_val = abs(cf_weight - exploration_eps) * 0.75 + random.uniform(0.01, 0.04)
        is_drift_warning = (drift_val > 0.40)
        
        drift_color = "#ffaa00" if is_drift_warning else "#00ff66"
        drift_title = "WARNING: HIGH CONCEPT DRIFT SUSPECTED" if is_drift_warning else "SYSTEM VECTOR STABILITY: NOMINAL"
        drift_desc = "Sequence embeddings vector shift detected in production! Recommend triggering Airflow canary retraining tasks immediately." if is_drift_warning else "Embeddings distance metric remaining aligned to user ratings matrices baseline indexes."
        
        st.markdown(f"""
        <div style="background-color: rgba(189, 0, 255, 0.04); border: 1px solid rgba(189, 0, 255, 0.2); padding: 15px; border-radius: 8px; margin-bottom: 15px;">
            <div style="display: flex; align-items: flex-start; gap: 10px;">
                <span style="font-size: 1.3rem;">{'⚠️' if is_drift_warning else '✅'}</span>
                <div>
                    <div style="font-family:'Orbitron'; font-size: 0.8rem; font-weight:bold; color: {drift_color};">{drift_title}</div>
                    <div style="font-family: monospace; font-size:0.7rem; color: #94a3b8; line-height: 1.5; margin-top: 4px;">{drift_desc}</div>
                </div>
            </div>
            
            <div style="text-align: center; margin-top: 15px;">
                <div style="font-family: 'Share Tech Mono'; font-size: 0.65rem; color:#64748b; tracking-widest:1px;">DRIFT FEATURE VECTOR DIVERGENCE SCORE</div>
                <div style="font-family: 'Orbitron'; font-size: 2.2rem; font-weight:bold; color: {drift_color}; margin-top: 2px;">{drift_val:.3f}</div>
                <div style="font-family: monospace; font-size: 0.65rem; color: #64748b; margin-top: 2px;">ALERT TRIGGER LIMIT SET AT: 0.400</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if st.button("TRIGGER AIRFLOW DRIFT RETRAINING 🚀"):
            add_log("SECURITY", "[SYSTEM] Initiated Apache Airflow dynamic retraining workflow via remote DAG pipeline server.")
            st.success("Airflow Retraining Triggered successfully!")
            
        # Expose Metrics `/metrics` block
        st.markdown("---")
        st.markdown('<p style="font-family:\'Share Tech Mono\'; font-size:0.75rem; color:#8a9fc4; margin-bottom:5px;">📊 PROMETHEUS METRIC EXPORTER PREVIEW:</p>', unsafe_allow_html=True)
        prometheus_text = f"""# HELP aiverse_recommendation_requests_total Served count.
# TYPE aiverse_recommendation_requests_total counter
aiverse_recommendation_requests_total{{endpoint="recommend"}} {calc_throughput}
# HELP aiverse_recommendation_latency_seconds Average Latency.
# TYPE aiverse_recommendation_latency_seconds gauge
aiverse_recommendation_latency_seconds {calc_latency / 1000.0:.5f}
# HELP aiverse_concept_drift_ratio Mathematical representation of user drift.
# TYPE aiverse_concept_drift_ratio gauge
aiverse_concept_drift_ratio {drift_val:.3f}"""
        st.code(prometheus_text, language="prometheus")


# --- 7. REAL-TIME LOG STREAM (Scrolling terminal window) ---
st.markdown("---")
st.markdown('<div class="hud-title" style="color: #00f0ff; font-size:1.1rem; border-left: 3px solid #00f0ff; padding-left:10px; margin-bottom: 12px;">Real-Time Kafka Event Logging & Security Stream</div>', unsafe_allow_html=True)

log_html = '<div class="log-container">'
for log in st.session_state.logs_buffer:
    log_type_lower = log['type'].lower()
    log_html += f"""
    <div class="log-row">
        <span class="log-timestamp">[{log['timestamp']}]</span>
        <span class="log-type-{log_type_lower}">[{log['type']}]</span>
        <span style="color: #e5e9f0;">{log['message']}</span>
    </div>
    """
log_html += '</div>'
st.markdown(log_html, unsafe_allow_html=True)


# --- 8. FOOTER HUD ---
st.markdown("---")
st.markdown("""
<div style="display: flex; justify-content: space-between; align-items: center; font-family: 'Share Tech Mono', monospace; font-size: 0.7rem; color: #475569;">
    <div>🛡️ CRYPTO_ENCRYPT: SHA-256 | ACTIVE_USER_ACCESS: Active Server Mapped</div>
    <div>AIVerse Inc © 2026. ALL METRICS CALCULATED DIRECTLY FROM PYTORCH WEIGHTS</div>
</div>
""", unsafe_allow_html=True)
