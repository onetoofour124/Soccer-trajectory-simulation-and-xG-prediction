import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# xG model deps
import joblib
import xg_train  # local module: extraction + training + feature spec

# --- helpers ---
def unit(v, eps=1e-12):
    n = np.linalg.norm(v)
    if n < eps:
        return np.array([1.0,0.0,0.0],dtype=float)
    return v/n

def rk4_step(f, y, t, dt, params):
    k1 = f(y,t,params)
    k2 = f(y+0.5*dt*k1, t+0.5*dt, params)
    k3 = f(y+0.5*dt*k2, t+0.5*dt, params)
    k4 = f(y+dt*k3, t+dt, params)
    return y + dt/6*(k1+2*k2+2*k3+k4)

# --- physics ---
def derivatives(state, t, params):
    x,y,z,vx,vy,vz,wx,wy,wz = state
    v = np.array([vx,vy,vz],dtype=float)
    omega = np.array([wx,wy,wz],dtype=float)
    m = params["m"]; R = params["R"]; rho=params["rho"]; g=params["g"]
    Cd=params["Cd"]; eps=params["eps"]; Cl_max=params["Cl_max"]; S0=params["S0"]
    wind=params["wind"]
    knuckle_enabled = params["knuckle_enabled"]
    Ck_max = params["Ck_max"]; S_c=params["S_c"]; f_knuckle=params["f_knuckle"]
    f_dir=params["f_dir"]; phase=params["knuckle_phase"]

    A = np.pi*R**2
    u = v - wind
    U = np.linalg.norm(u)
    common = rho*A/(2*m)

    # gravity
    a_g = np.array([0.0,0.0,-g],dtype=float)

    # drag
    a_d = -common*Cd*U*u

    # Magnus
    c = np.cross(omega,u)
    c_mag = np.linalg.norm(c)
    n_hat = c/(c_mag+eps)
    S = R*np.linalg.norm(omega)/(U+eps)
    Cl = Cl_max*S/(S+S0)
    a_m = common*Cl*U**2*n_hat

    # Knuckleball
    a_k = np.array([0.0,0.0,0.0],dtype=float)
    if knuckle_enabled and U>eps:
        fade = max(0.0, 1-S/S_c)
        if fade>0.0:
            u_hat = u/(U+eps)
            ref = np.array([0.0,0.0,1.0])
            if abs(np.dot(u_hat,ref))>0.9:
                ref=np.array([1.0,0.0,0.0])
            e1 = np.cross(u_hat,ref); e1/=np.linalg.norm(e1)+eps
            e2 = np.cross(u_hat,e1); e2/=np.linalg.norm(e2)+eps
            phi = 2*np.pi*f_dir*t
            n_k = np.cos(phi)*e1 + np.sin(phi)*e2
            Ck = Ck_max*np.sin(2*np.pi*f_knuckle*t+phase)
            a_k = common*U**2*fade*Ck*n_k

    a = a_g + a_d + a_m + a_k

    # Spin decay
    domega_dt = -0.98*omega

    return np.concatenate([[vx,vy,vz],a,domega_dt])

# --- simulation ---
def simulate_trajectory(params, r0, v0, omega0, dt, t_max):
    state = np.concatenate([r0,v0,omega0])
    times=[0.0]; states=[state.copy()]; t=0.0
    while t<t_max:
        nxt = rk4_step(derivatives,state,t,dt,params)
        t_next = t+dt
        states.append(nxt.copy()); times.append(t_next)
        if nxt[2]<=0:
            z_prev = state[2]; z_next = nxt[2]
            if z_prev>0:
                alpha = z_prev/(z_prev-z_next)
                interp = state + alpha*(nxt-state)
                interp_t = t + alpha*dt
                states[-1] = interp
                times[-1] = interp_t
            break
        state = nxt; t=t_next
    states = np.array(states); times=np.array(times)
    r = states[:,0:3]; v = states[:,3:6]; omega = states[:,6:9]
    return times, r, v, omega

# --- plotting helpers ---
def scene_axis(title, lo, hi):
    return dict(
        title=title,
        range=[lo, hi],
        showbackground=False,
        showspikes=False,
        zeroline=True,
        zerolinecolor="black",
        zerolinewidth=4,
        showline=True,
        linecolor="black",
        linewidth=5,
        gridcolor="black",
        gridwidth=2,
    )

def scene_camera(active_prop):
    return dict(
        eye=dict(x=1.8, y=1.6, z=0.9),
        up=dict(x=0, y=0, z=1),
    )

def soccer_goal_traces(goal_x, width=7.32, height=2.44, depth=1.5):
    y_left = -width/2
    y_right = width/2
    x_back = goal_x + depth

    frame_lines = [
        ([goal_x, goal_x], [y_left, y_left], [0, height]),
        ([goal_x, goal_x], [y_right, y_right], [0, height]),
        ([goal_x, goal_x], [y_left, y_right], [height, height]),
        ([goal_x, x_back], [y_left, y_left], [height, height]),
        ([goal_x, x_back], [y_right, y_right], [height, height]),
        ([x_back, x_back], [y_left, y_right], [height, height]),
        ([goal_x, x_back], [y_left, y_left], [0, 0]),
        ([goal_x, x_back], [y_right, y_right], [0, 0]),
    ]

    traces = [
        go.Scatter3d(
            x=x, y=y, z=z, mode="lines",
            line=dict(color="white", width=7),
            name="Soccer goal",
            showlegend=i == 0,
        )
        for i, (x, y, z) in enumerate(frame_lines)
    ]

    net_opacity = 0.38
    net_surfaces = [
        # back
        ([x_back, x_back, x_back, x_back], [y_left, y_right, y_right, y_left], [0, 0, height, height]),
        # top
        ([goal_x, goal_x, x_back, x_back], [y_left, y_right, y_right, y_left], [height, height, height, height]),
        # left side
        ([goal_x, x_back, x_back, goal_x], [y_left, y_left, y_left, y_left], [0, 0, height, height]),
        # right side
        ([goal_x, x_back, x_back, goal_x], [y_right, y_right, y_right, y_right], [0, 0, height, height]),
    ]
    for i, (x, y, z) in enumerate(net_surfaces):
        traces.append(go.Mesh3d(
            x=x, y=y, z=z,
            i=[0, 0], j=[1, 2], k=[2, 3],
            color="lightgray", opacity=net_opacity,
            name="Goal net" if i == 0 else "Goal side net",
            showlegend=False,
        ))
    spot_x = goal_x - 11.0
    spot_radius = 0.18
    spot_theta = np.linspace(0, 2*np.pi, 32, endpoint=False)
    spot_xs = np.concatenate([[spot_x], spot_x + spot_radius*np.cos(spot_theta)])
    spot_ys = np.concatenate([[0.0], spot_radius*np.sin(spot_theta)])
    spot_zs = np.full_like(spot_xs, 0.02)
    traces.append(go.Mesh3d(
        x=spot_xs,
        y=spot_ys,
        z=spot_zs,
        i=np.zeros(32, dtype=int),
        j=np.arange(1, 33),
        k=np.concatenate([np.arange(2, 33), [1]]),
        color="white",
        opacity=1.0,
        name="Penalty spot",
        showlegend=True,
    ))
    bounds = np.array([
        [goal_x, y_left, 0],
        [goal_x, y_right, height],
        [spot_x, 0, 0],
        [x_back, y_left, 0],
        [x_back, y_right, height],
    ])
    return traces, bounds

def strike_zone_traces(plate_x, width=0.43, bottom=0.48, top=1.19, depth=0.06):
    y_left = -width/2
    y_right = width/2
    x_front = plate_x - depth/2
    x_back = plate_x + depth/2
    frame_lines = [
        # front rectangle on the y-z plane
        ([plate_x, plate_x], [y_left, y_right], [bottom, bottom]),
        ([plate_x, plate_x], [y_right, y_right], [bottom, top]),
        ([plate_x, plate_x], [y_right, y_left], [top, top]),
        ([plate_x, plate_x], [y_left, y_left], [top, bottom]),
        # slight x-depth so the upright frame cannot visually collapse
        ([x_front, x_back], [y_left, y_left], [bottom, bottom]),
        ([x_front, x_back], [y_right, y_right], [bottom, bottom]),
        ([x_front, x_back], [y_left, y_left], [top, top]),
        ([x_front, x_back], [y_right, y_right], [top, top]),
    ]
    traces = []
    for i, (x, y, z) in enumerate(frame_lines):
        traces.append(go.Scatter3d(
            x=x, y=y, z=z, mode="lines",
            line=dict(color="orange", width=12),
            name="Strike zone",
            showlegend=i == 0,
        ))
    traces.append(go.Mesh3d(
        x=[plate_x, plate_x, plate_x, plate_x],
        y=[y_left, y_right, y_right, y_left],
        z=[bottom, bottom, top, top],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="orange", opacity=0.55,
        name="Strike zone face", showlegend=False,
    ))
    bounds = np.array([
        [x_front, y_left, bottom],
        [x_back, y_right, top],
    ])
    return traces, bounds

def target_crossing(r, active_prop, ball_radius):
    if active_prop == "Soccer goal":
        target_x = 20.0
        y_min, y_max = -7.32/2, 7.32/2
        z_min, z_max = 0.0, 2.44
        target_name = "goal"
    elif active_prop == "Baseball strike zone":
        target_x = 18.44
        y_min, y_max = -0.43/2, 0.43/2
        z_min, z_max = 0.48, 1.19
        target_name = "strike zone"
    else:
        return None

    point = None
    for i in range(1, len(r)):
        x0 = r[i-1, 0]
        x1 = r[i, 0]
        if (x0 - target_x) * (x1 - target_x) <= 0 and x0 != x1:
            alpha = (target_x - x0) / (x1 - x0)
            if 0.0 <= alpha <= 1.0:
                point = r[i-1] + alpha*(r[i] - r[i-1])
                break

    reached_plane = point is not None
    if point is None:
        idx = int(np.argmin(np.abs(r[:,0] - target_x)))
        point = r[idx]

    y = point[1]
    z = point[2]
    inside = y_min <= y <= y_max and z_min <= z <= z_max

    if active_prop == "Soccer goal":
        near_left_post = abs(y - y_min) <= ball_radius and 0.0 <= z <= z_max
        near_right_post = abs(y - y_max) <= ball_radius and 0.0 <= z <= z_max
        near_crossbar = abs(z - z_max) <= ball_radius and y_min <= y <= y_max
        if not reached_plane:
            status = "Did not reach goal plane"
        elif near_left_post or near_right_post:
            status = "Hit goal post"
        elif near_crossbar:
            status = "Hit crossbar"
        elif inside:
            status = "Entered goal"
        else:
            status = "Missed goal"
    else:
        if not reached_plane:
            status = "Did not reach strike-zone plane"
        elif inside:
            status = "Hit strike zone"
        else:
            status = "Missed strike zone"

    return {
        "point": point,
        "status": status,
        "target_name": target_name,
        "reached_plane": reached_plane,
    }

# =====================================================
# xG MODEL (loaded once, cached) -- used by xG tab below
# =====================================================
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__) or ".", "xg_artifacts")
DATA_DIR = os.path.join(os.path.dirname(__file__) or ".", "sports data")
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
GOAL_WIDTH_M = 7.32
SB_LENGTH = 120.0
SB_WIDTH = 80.0
M_TO_YARDS = 1.0936133
PENALTY_XG = 0.7835
XG_PLOT_CONFIG = {
    "scrollZoom": False,
    "displayModeBar": False,
    "doubleClick": False,
    "displaylogo": False,
}


def meters_to_sb_x(x):
    return float(x) * SB_LENGTH / PITCH_LENGTH_M


def meters_to_sb_y(y):
    return float(y) * SB_WIDTH / PITCH_WIDTH_M


def sb_to_m_x(x):
    return float(x) * PITCH_LENGTH_M / SB_LENGTH


def sb_to_m_y(y):
    return float(y) * PITCH_WIDTH_M / SB_WIDTH


@st.cache_resource(show_spinner="Loading / training xG model ...")
def get_xg_models():
    """Load saved logistic xG artifact; if absent, train it inline from sports data/."""
    log_path = os.path.join(ARTIFACT_DIR, "xg_logistic.pkl")
    metrics_path = os.path.join(ARTIFACT_DIR, "metrics.json")

    if not os.path.exists(log_path):
        # Train inline. Mirrors xg_train.main but in-memory.
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
        from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

        df = xg_train.load_dataset(DATA_DIR)
        for col in xg_train.NUM_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())
        X = df[xg_train.NUM_FEATURES + xg_train.CAT_FEATURES].copy()
        y = df["is_goal"].astype(int).values
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        metrics = {}
        fitted = {}
        for name, model in [
            ("logistic", LogisticRegression(max_iter=2000, C=1.0)),
        ]:
            pipe = xg_train.build_pipeline(model)
            cvp = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
            pipe.fit(X_tr, y_tr)
            pte = pipe.predict_proba(X_te)[:, 1]
            metrics[name] = {
                "cv":   {"auc": float(roc_auc_score(y_tr, cvp)),
                         "log_loss": float(log_loss(y_tr, np.clip(cvp, 1e-6, 1-1e-6))),
                         "brier": float(brier_score_loss(y_tr, cvp))},
                "test": {"auc": float(roc_auc_score(y_te, pte)),
                         "log_loss": float(log_loss(y_te, np.clip(pte, 1e-6, 1-1e-6))),
                         "brier": float(brier_score_loss(y_te, pte))},
            }
            fitted[name] = pipe
        os.makedirs(ARTIFACT_DIR, exist_ok=True)
        joblib.dump(fitted["logistic"], log_path)
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        df.to_csv(os.path.join(ARTIFACT_DIR, "shots_features.csv"), index=False)
    else:
        fitted = {
            "logistic": joblib.load(log_path),
        }
        metrics = (json.load(open(metrics_path))
                   if os.path.exists(metrics_path) else {})
        if metrics:
            metrics = {"logistic": metrics.get("logistic", {})}
    return fitted, metrics


def predict_xg(models, feature_dict):
    """Build a one-row DataFrame in the model's expected schema and predict."""
    cols = xg_train.NUM_FEATURES + xg_train.CAT_FEATURES
    row = {c: feature_dict.get(c) for c in cols}
    df = pd.DataFrame([row])
    for c in xg_train.NUM_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return {name: float(m.predict_proba(df)[0, 1]) for name, m in models.items()}


# =====================================================
# APP LAYOUT (tabs)
# =====================================================
st.set_page_config(page_title="3D Ball Trajectory Simulator + xG Model", layout="wide")
st.title("Trajectory Simulator + Soccer xG Model")

tab_phys, tab_xg = st.tabs(["3D Trajectory Simulator", "xG Model"])

with tab_phys:
    st.header("3D Trajectory Simulator")
    left_col, right_col = st.columns([1,2])

    with left_col:
        st.header("Inputs")
        ball_setup = st.radio("Ball setup", ["Preset ball", "Custom ball"], horizontal=True)
        preset_tab, custom_tab = st.tabs(["Preset Balls","Custom Ball"])

        ball_presets = {
            "Soccer Ball": {"m":0.43,"R":0.11,"Cd":0.25,"Cl_max":0.25,"S0":0.20,
                            "knuckle_enabled":True,"Ck_max":0.045,"S_c":0.055,"f_knuckle":2.6,"f_dir":0.8,"knuckle_phase":0.0},
            "Baseball": {"m":0.145,"R":0.037,"Cd":0.30,"Cl_max":0.25,"S0":0.20,
                         "knuckle_enabled":True,"Ck_max":0.06,"S_c":0.05,"f_knuckle":3.5,"f_dir":1.1,"knuckle_phase":0.0}
        }

        with preset_tab:
            ball_choice = st.selectbox("Select a preset", list(ball_presets.keys()))
            preset_params = ball_presets[ball_choice]
            st.caption(f"Mass: {preset_params['m']} kg, Radius: {preset_params['R']} m")
            st.caption(f"Cd: {preset_params['Cd']}, Cl_max: {preset_params['Cl_max']}, S0: {preset_params['S0']}")
            st.caption(f"Knuckle: {preset_params['knuckle_enabled']}, Ck_max: {preset_params['Ck_max']}, S_c: {preset_params['S_c']}")
            st.caption(f"f_knuckle: {preset_params['f_knuckle']} Hz, f_dir: {preset_params['f_dir']} Hz")

        with custom_tab:
            st.subheader("Custom Ball")
            m = st.number_input("Mass (kg)",min_value=0.0,value=0.43,step=0.01)
            R = st.number_input("Radius (m)",min_value=0.0,value=0.11,step=0.005)
            Cd = st.number_input("Cd",min_value=0.0,value=0.25,step=0.01)
            Cl_max = st.number_input("Cl_max",min_value=0.0,value=0.25,step=0.01)
            S0 = st.number_input("S0",min_value=0.0,value=0.20,step=0.01)
            knuckle_enabled = st.checkbox("Enable knuckleball",value=True)
            Ck_max = st.number_input("Ck_max",min_value=0.0,value=0.045,step=0.005)
            S_c = st.number_input("S_c",min_value=0.0,value=0.055,step=0.005)
            f_knuckle = st.number_input("f_knuckle (Hz)",min_value=0.0,value=2.6,step=0.1)
            f_dir = st.number_input("f_dir (Hz)",min_value=0.0,value=0.8,step=0.1)
            knuckle_phase = st.number_input("Knuckle phase",value=0.0,step=0.1)
            custom_params = {"m":m,"R":R,"Cd":Cd,"Cl_max":Cl_max,"S0":S0,
                             "knuckle_enabled":knuckle_enabled,"Ck_max":Ck_max,"S_c":S_c,
                             "f_knuckle":f_knuckle,"f_dir":f_dir,"knuckle_phase":knuckle_phase}

        preset = preset_params if ball_setup == "Preset ball" else custom_params

        st.subheader("Velocity Vector")
        c = st.columns(3)
        vdx = c[0].number_input("v̂x",value=1.0,step=0.1)
        vdy = c[1].number_input("v̂y",value=0.0,step=0.1)
        vdz = c[2].number_input("v̂z",value=0.2,step=0.1)
        vmag = st.number_input("|v0| (m/s)",min_value=0.0,value=25.0,step=1.0)

        st.subheader("Spin Vector")
        c = st.columns(3)
        wdx = c[0].number_input("ω̂x",value=0.0,step=0.1)
        wdy = c[1].number_input("ω̂y",value=1.0,step=0.1)
        wdz = c[2].number_input("ω̂z",value=0.0,step=0.1)
        wrot = st.number_input("|ω0| (rotations/s)",min_value=0.0,value=8.0,step=0.5)

        st.subheader("Wind Vector")
        c = st.columns(3)
        ndx = c[0].number_input("ŵx",value=1.0,step=0.1)
        ndy = c[1].number_input("ŵy",value=0.0,step=0.1)
        ndz = c[2].number_input("ŵz",value=0.0,step=0.1)
        wspeed = st.number_input("|wind| (m/s)",min_value=0.0,value=2.0,step=0.5)

        st.subheader("Simulation Settings")
        if ball_setup == "Preset ball" and ball_choice == "Baseball":
            default_launch = (0.0, 0.0, 1.8)
        else:
            default_launch = (0.0, 0.0, 0.0)
        c = st.columns(3)
        x0 = c[0].number_input("Launch x0 (m)",value=default_launch[0],step=0.1,key=f"x0_{ball_setup}_{ball_choice}")
        y0 = c[1].number_input("Launch y0 (m)",value=default_launch[1],step=0.1,key=f"y0_{ball_setup}_{ball_choice}")
        z0 = c[2].number_input("Launch z0 (m)",min_value=0.0,value=default_launch[2],step=0.1,key=f"z0_{ball_setup}_{ball_choice}")
        c = st.columns(2)
        dt = c[0].number_input("Time step dt (s)",min_value=0.0001,value=0.002,format="%.4f")
        tmax = c[1].number_input("Max time tmax (s)",min_value=0.0,value=15.0,step=1.0)

        prop_choice = st.selectbox("Scene prop", ["Auto from preset", "Soccer goal", "Baseball strike zone", "None"])
        st.caption("Graphs update automatically when inputs change.")

    with right_col:
        v_dir = unit(np.array([vdx,vdy,vdz]))
        omega_dir = unit(np.array([wdx,wdy,wdz]))
        wind_dir = unit(np.array([ndx,ndy,ndz]))

        v0 = vmag*v_dir
        omega0 = (2*np.pi*wrot)*omega_dir
        wind0 = wspeed*wind_dir

        params = preset.copy()
        params.update({"rho":1.225,"g":9.81,"eps":1e-8,"wind":wind0})

        times,r,v,omega = simulate_trajectory(params,np.array([x0,y0,z0]),v0,omega0,dt,tmax)

        st.subheader("3D Trajectory")
        fig = go.Figure()

        active_prop = prop_choice
        if active_prop == "Auto from preset":
            if ball_setup == "Preset ball" and ball_choice == "Soccer Ball":
                active_prop = "Soccer goal"
            elif ball_setup == "Preset ball" and ball_choice == "Baseball":
                active_prop = "Baseball strike zone"
            else:
                active_prop = "None"

        prop_traces = []
        if active_prop == "Soccer goal":
            goal_x = 20.0
            prop_traces, _ = soccer_goal_traces(goal_x)
        elif active_prop == "Baseball strike zone":
            plate_x = 18.44
            prop_traces, _ = strike_zone_traces(plate_x)
        target_result = target_crossing(r, active_prop, params["R"])

        x_min,x_max = -30.0, 30.0
        y_min,y_max = -30.0, 30.0
        z_min,z_max = 0.0, 30.0

        xx,yy = np.meshgrid(np.linspace(x_min,x_max,2), np.linspace(y_min,y_max,2))
        zz = np.zeros_like(xx)
        fig.add_trace(go.Surface(x=xx,y=yy,z=zz,colorscale=[[0,"green"],[1,"green"]],showscale=False,opacity=0.35))

        for trace in prop_traces:
            fig.add_trace(trace)

        fig.add_trace(go.Scatter3d(x=r[:,0],y=r[:,1],z=r[:,2],mode="lines",line=dict(color="blue",width=5),name="Trajectory"))
        fig.add_trace(go.Scatter3d(x=[r[0,0]],y=[r[0,1]],z=[r[0,2]],mode="markers",marker=dict(size=7,color="red"),name="Start"))
        if target_result is not None:
            p = target_result["point"]
            fig.add_trace(go.Scatter3d(
                x=[p[0]], y=[p[1]], z=[p[2]],
                mode="markers",
                marker=dict(size=5, color="black"),
                name=target_result["status"],
                hovertemplate=(
                    f"{target_result['status']}<br>"
                    "x=%{x:.2f} m<br>y=%{y:.2f} m<br>z=%{z:.2f} m"
                    "<extra></extra>"
                ),
            ))

        scene_dict = dict(
            xaxis=scene_axis("x (m)", x_min, x_max),
            yaxis=scene_axis("y (m)", y_min, y_max),
            zaxis=scene_axis("z (m)", z_min, z_max),
            aspectmode="manual",
            aspectratio=dict(x=2, y=2, z=1),
            camera=scene_camera(active_prop),
        )

        fig.update_layout(scene=scene_dict,height=650,margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig,width="stretch")
        if target_result is not None:
            p = target_result["point"]
            st.metric("Target result", target_result["status"])
            st.caption(f"Point: x={p[0]:.2f} m, y={p[1]:.2f} m, z={p[2]:.2f} m")

        st.subheader("Position vs Time")
        colP1,colP2,colP3 = st.columns(3)
        for col,data,label in zip([colP1,colP2,colP3],[r[:,0],r[:,1],r[:,2]],["x","y","z"]):
            fig_p,ax = plt.subplots(figsize=(4.5,3))
            ax.plot(times,data); ax.set_xlabel("t (s)"); ax.set_ylabel(f"{label} (m)")
            col.pyplot(fig_p); plt.close(fig_p)


# =====================================================
# xG MODEL TAB
# =====================================================
with tab_xg:
    st.header("Expected Goals (xG) Model")
    st.caption(
        "Trained on StatsBomb open-data shots (~1k shots from 40 matches in `sports data/`). "
        "Place shooter, goalkeeper, and defenders on the attacking half; "
        "select shot context to get xG from a logistic regression model."
    )

    try:
        models, train_metrics = get_xg_models()
    except Exception as ex:
        st.error(f"Could not load/train xG models: {ex}")
        st.stop()

    xg_left, xg_right = st.columns([1, 2])

    # ---------- INPUT COLUMN ----------
    with xg_left:
        st.subheader("Shot setup")
        if "xg_shooter" in st.session_state:
            old_x, old_y = st.session_state["xg_shooter"]
            if old_x > PITCH_LENGTH_M or old_y > PITCH_WIDTH_M:
                st.session_state["xg_shooter"] = (sb_to_m_x(old_x), sb_to_m_y(old_y))
        if "xg_gk" in st.session_state:
            old_x, old_y = st.session_state["xg_gk"]
            if old_x > PITCH_LENGTH_M or old_y > PITCH_WIDTH_M:
                st.session_state["xg_gk"] = (sb_to_m_x(old_x), sb_to_m_y(old_y))
        if "xg_defs" in st.session_state:
            old_defs = st.session_state["xg_defs"].copy()
            if not old_defs.empty and (
                old_defs["x"].max() > PITCH_LENGTH_M or old_defs["y"].max() > PITCH_WIDTH_M
            ):
                old_defs["x"] = old_defs["x"].apply(sb_to_m_x)
                old_defs["y"] = old_defs["y"].apply(sb_to_m_y)
                st.session_state["xg_defs"] = old_defs
        if "xg_shooter" not in st.session_state:
            st.session_state["xg_shooter"] = (94.5, 34.0)
        if "xg_gk" not in st.session_state:
            st.session_state["xg_gk"] = (103.25, 34.0)

        cs = st.columns(2)
        sx = cs[0].number_input("Shooter x (m)", PITCH_LENGTH_M / 2, PITCH_LENGTH_M,
                                value=float(st.session_state["xg_shooter"][0]), step=0.5)
        sy = cs[1].number_input("Shooter y (m)", 0.0, PITCH_WIDTH_M,
                                value=float(st.session_state["xg_shooter"][1]), step=0.5)
        st.session_state["xg_shooter"] = (sx, sy)

        cg = st.columns(2)
        gx = cg[0].number_input("Goalkeeper x (m)", PITCH_LENGTH_M / 2, PITCH_LENGTH_M,
                                value=float(st.session_state["xg_gk"][0]), step=0.5)
        gy = cg[1].number_input("Goalkeeper y (m)", 0.0, PITCH_WIDTH_M,
                                value=float(st.session_state["xg_gk"][1]), step=0.5)
        st.session_state["xg_gk"] = (gx, gy)

        st.markdown("**Defenders (excl. goalkeeper)** — edit the table to add/move/remove:")
        if "xg_defs" not in st.session_state:
            st.session_state["xg_defs"] = pd.DataFrame({
                "x": [96.25, 96.25, 91.88],
                "y": [31.45, 36.55, 34.0],
            })
        def_df = st.data_editor(
            st.session_state["xg_defs"],
            num_rows="dynamic",
            width="stretch",
            key="xg_def_editor",
            column_config={
                "x": st.column_config.NumberColumn("x (m)", min_value=0.0, max_value=PITCH_LENGTH_M, step=0.5),
                "y": st.column_config.NumberColumn("y (m)", min_value=0.0, max_value=PITCH_WIDTH_M, step=0.5),
            },
        )
        st.session_state["xg_defs"] = def_df

        st.subheader("Shot context")
        body_part = st.selectbox(
            "Body part",
            ["Right Foot", "Left Foot", "Head", "Other"], index=0)
        shot_type = st.selectbox(
            "Shot type",
            ["Open Play", "Free Kick", "Corner", "Penalty", "Kick Off"], index=0)
        technique = st.selectbox(
            "Technique",
            ["Normal", "Volley", "Half Volley", "Lob", "Overhead Kick",
             "Backheel", "Diving Header"], index=0)
        first_time = st.checkbox("First-time shot", value=False)
        under_pressure = st.checkbox("Under pressure", value=False)

        st.markdown("**Key pass that set up the shot**")
        pass_height = st.selectbox(
            "Pass height", ["Ground Pass", "Low Pass", "High Pass", "Unknown"], index=0)
        cp = st.columns(3)
        pass_cross = cp[0].checkbox("Cross", value=False)
        pass_through = cp[1].checkbox("Through ball", value=False)
        pass_cutback = cp[2].checkbox("Cut-back", value=False)
        pass_length_m = st.number_input("Pass length (m)", 0.0, 75.0, value=14.0, step=1.0)
        dwell = st.number_input("Seconds in possession before shot", 0.0, 120.0, value=8.0, step=1.0)

    # ---------- compute features ----------
    GOAL_X_M = PITCH_LENGTH_M
    GOAL_C_M = PITCH_WIDTH_M / 2
    LP_M = GOAL_C_M - GOAL_WIDTH_M / 2
    RP_M = GOAL_C_M + GOAL_WIDTH_M / 2
    GOAL_DEPTH_M = 1.5
    PENALTY_SPOT_DISTANCE_M = 11.0
    GOAL_X_SB = xg_train.GOAL_X
    GOAL_C_SB = xg_train.GOAL_CENTER_Y
    LP_SB, RP_SB = xg_train.LEFT_POST_Y, xg_train.RIGHT_POST_Y

    sx_sb = meters_to_sb_x(sx)
    sy_sb = meters_to_sb_y(sy)
    gx_sb = meters_to_sb_x(gx)
    gy_sb = meters_to_sb_y(gy)
    pass_length = pass_length_m * M_TO_YARDS

    distance = xg_train.shot_distance(sx_sb, sy_sb)
    angle = xg_train.shot_angle(sx_sb, sy_sb)
    y_abs = abs(sy_sb - GOAL_C_SB)
    gk_dist = float(np.hypot(sx_sb - gx_sb, sy_sb - gy_sb))
    gk_to_goal = float(np.hypot(GOAL_X_SB - gx_sb, GOAL_C_SB - gy_sb))

    def_pts_m = [(float(r["x"]), float(r["y"]))
               for _, r in def_df.dropna().iterrows()]
    def_pts_sb = [(meters_to_sb_x(dx), meters_to_sb_y(dy)) for dx, dy in def_pts_m]
    if def_pts_sb:
        ddists = [float(np.hypot(sx_sb - dx, sy_sb - dy)) for dx, dy in def_pts_sb]
        nearest_def = float(min(ddists))
        n3m = int(sum(1 for d in ddists if d <= 3.0))
        ntri = int(sum(1 for dx, dy in def_pts_sb
                       if xg_train.point_in_triangle((dx, dy), (sx_sb, sy_sb),
                                                     (GOAL_X_SB, LP_SB), (GOAL_X_SB, RP_SB))))
    else:
        nearest_def, n3m, ntri = 30.0, 0, 0

    feature_dict = {
        "distance": distance, "angle": angle, "x": sx_sb, "y_abs": y_abs,
        "gk_dist": gk_dist, "gk_to_goal_dist": gk_to_goal,
        "nearest_def_dist": nearest_def,
        "n_def_3m": n3m, "n_def_in_triangle": ntri,
        "pass_length": pass_length, "shot_seconds_in_possession": dwell,
        "body_part": body_part, "shot_type": shot_type, "technique": technique,
        "pass_height": pass_height,
        "pass_cross": bool(pass_cross),
        "pass_through_ball": bool(pass_through),
        "pass_cutback": bool(pass_cutback),
        "first_time": bool(first_time),
        "under_pressure": bool(under_pressure),
    }
    preds = predict_xg(models, feature_dict)
    if shot_type == "Penalty":
        preds = {"logistic": PENALTY_XG}

    # ---------- VISUALIZATION COLUMN ----------
    with xg_right:
        st.subheader("Pitch view")
        pf = go.Figure()
        pitch_lines = [
            ([PITCH_LENGTH_M / 2, PITCH_LENGTH_M, PITCH_LENGTH_M, PITCH_LENGTH_M / 2, PITCH_LENGTH_M / 2],
             [0, 0, PITCH_WIDTH_M, PITCH_WIDTH_M, 0]),
            ([89.25, PITCH_LENGTH_M, PITCH_LENGTH_M, 89.25, 89.25], [13.84, 13.84, 54.16, 54.16, 13.84]),
            ([99.5, PITCH_LENGTH_M, PITCH_LENGTH_M, 99.5, 99.5], [24.84, 24.84, 43.16, 43.16, 24.84]),
            ([PITCH_LENGTH_M / 2, PITCH_LENGTH_M / 2], [0, PITCH_WIDTH_M]),
            ([PITCH_LENGTH_M, PITCH_LENGTH_M], [LP_M, RP_M]),
        ]
        for xs, ys in pitch_lines:
            pf.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                    line=dict(color="white", width=2),
                                    showlegend=False, hoverinfo="skip"))
        pf.add_shape(
            type="rect",
            x0=PITCH_LENGTH_M,
            x1=PITCH_LENGTH_M + GOAL_DEPTH_M,
            y0=LP_M,
            y1=RP_M,
            line=dict(color="white", width=3),
            fillcolor="rgba(255,255,255,0.18)",
            layer="below",
        )
        pf.add_annotation(
            x=PITCH_LENGTH_M + GOAL_DEPTH_M / 2,
            y=GOAL_C_M,
            text="Goal",
            showarrow=False,
            font=dict(color="white", size=12),
            textangle=-90,
        )
        pf.add_trace(go.Scatter(
            x=[PITCH_LENGTH_M - PENALTY_SPOT_DISTANCE_M],
            y=[GOAL_C_M],
            mode="markers",
            marker=dict(size=7, color="white", symbol="circle"),
            name="Penalty spot",
            hovertemplate="penalty spot (%{x:.1f} m, %{y:.1f} m)<extra></extra>",
        ))
        pf.add_trace(go.Scatter(x=[94.5], y=[34.0], mode="markers",
                                marker=dict(size=6, color="white", symbol="circle"),
                                showlegend=False, hoverinfo="skip"))
        pf.add_trace(go.Scatter(
            x=[sx, GOAL_X_M, GOAL_X_M, sx], y=[sy, LP_M, RP_M, sy],
            mode="lines", fill="toself",
            fillcolor="rgba(255,200,80,0.18)",
            line=dict(color="rgba(255,200,80,0.7)", width=1),
            name="Shot triangle", hoverinfo="skip"))
        if def_pts_m:
            pf.add_trace(go.Scatter(
                x=[p[0] for p in def_pts_m], y=[p[1] for p in def_pts_m],
                mode="markers", marker=dict(size=9, color="red", symbol="x"),
                name="Defenders",
                hovertemplate="defender (%{x:.1f} m, %{y:.1f} m)<extra></extra>"))
        pf.add_trace(go.Scatter(
            x=[gx], y=[gy], mode="markers",
            marker=dict(size=10, color="cyan", symbol="diamond",
                        line=dict(color="black", width=1)),
            name="Goalkeeper",
            hovertemplate="GK (%{x:.1f} m, %{y:.1f} m)<extra></extra>"))
        pf.add_trace(go.Scatter(
            x=[sx], y=[sy], mode="markers+text",
            marker=dict(size=11, color="yellow", symbol="circle",
                        line=dict(color="black", width=1)),
            text=["shooter"], textposition="top center",
            name="Shooter",
            hovertemplate="shooter (%{x:.1f} m, %{y:.1f} m)<extra></extra>"))

        pf.update_layout(
            xaxis=dict(range=[PITCH_LENGTH_M / 2, PITCH_LENGTH_M + GOAL_DEPTH_M], showgrid=False, zeroline=False,
                       title="x (m)", fixedrange=True),
            yaxis=dict(range=[0, PITCH_WIDTH_M], showgrid=False, zeroline=False,
                       scaleanchor="x", scaleratio=1, title="y (m)", fixedrange=True),
            plot_bgcolor="#2e7d32", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"),
            height=520, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(bgcolor="rgba(0,0,0,0.3)"),
            dragmode=False,
            uirevision="xg_pitch_meters",
        )
        st.plotly_chart(pf, width="stretch", config=XG_PLOT_CONFIG)

        st.subheader("xG prediction")
        metric_label = "Penalty xG" if shot_type == "Penalty" else "Logistic Regression xG"
        st.metric(metric_label, f"{preds['logistic']:.3f}")
        if shot_type == "Penalty":
            st.caption("Penalties use StatsBomb's fixed penalty xG instead of the open-play logistic model.")

        with st.expander("Model input values"):
            st.caption(
                "These are the computed inputs used for the xG prediction. "
                "Pitch locations are converted back to the model's original StatsBomb scale."
            )
            disp = pd.DataFrame([feature_dict]).T
            disp.columns = ["value"]
            disp["value"] = disp["value"].astype(str)
            st.dataframe(disp, width="stretch")

       
