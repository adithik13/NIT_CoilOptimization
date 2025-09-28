#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
os.makedirs("figs", exist_ok=True)
import joblib
from tensorflow import keras
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score


# In[3]:


data_path = r'/blue/eel5840/akatikhaneni/research/coils/data/cleaned_air_dataset.csv'
df = pd.read_csv(data_path)


# In[6]:


feature_cols = ["Outer R [mm]", "Inner R [mm]", "Freq [MHz]"]
target_col = ['Q_factor []']
X = df[feature_cols].values
y = df[target_col].values

# Scaling
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()
X_scaled = scaler_x.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

# Model
# def create_model():
#     model = tf.keras.Sequential([
#         tf.keras.layers.Input(shape=(X.shape[1],)),
#         tf.keras.layers.Dense(512),
#         tf.keras.layers.LeakyReLU(),
#         tf.keras.layers.BatchNormalization(),
#         tf.keras.layers.Dropout(0.1),
#         tf.keras.layers.Dense(256),
#         tf.keras.layers.LeakyReLU(),
#         tf.keras.layers.BatchNormalization(),
#         tf.keras.layers.Dropout(0.1),
#         tf.keras.layers.Dense(128),
#         tf.keras.layers.LeakyReLU(),
#         tf.keras.layers.Dense(1, activation='softplus')
#     ])
#     return model

def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X.shape[1],)),
        tf.keras.layers.Dense(256),  # Reduced from 512
        tf.keras.layers.LeakyReLU(),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128),  # Reduced from 256
        tf.keras.layers.LeakyReLU(),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64),   # Reduced from 128
        tf.keras.layers.LeakyReLU(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='softplus')
    ])
    return model

# Adaptation
def adapt_weights(model, x_supp, y_supp, inner_lr):
    with tf.GradientTape() as tape:
        y_pred = model(x_supp)
        loss = tf.keras.losses.MeanSquaredError()(y_supp, y_pred)
    grads = tape.gradient(loss, model.trainable_variables)
    return [w - inner_lr * g for w, g in zip(model.trainable_variables, grads)]

# MAML training
def train_maml(X_train, y_train, epochs=100, num_tasks=5, k_shot=10, inner_lr=0.05, meta_lr=0.0003, inner_steps=5):
    meta_model = create_model()
    meta_optimizer = tf.keras.optimizers.AdamW(learning_rate=meta_lr, weight_decay=1e-4)
    meta_loss = tf.keras.losses.MeanSquaredError()

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    early_stop_counter = 0
    patience = 20

    lr_scheduler = tf.keras.optimizers.schedules.CosineDecay(initial_learning_rate=meta_lr, decay_steps=epochs)

    for epoch in range(epochs):
        tasks = []
        for _ in range(num_tasks):
            idx = np.random.choice(len(X_train), 2 * k_shot, replace=False)
            x_supp, x_query = X_train[idx[:k_shot]], X_train[idx[k_shot:]]
            y_supp, y_query = y_train[idx[:k_shot]], y_train[idx[k_shot:]]
            tasks.append(((x_supp, y_supp), (x_query, y_query)))

        meta_grads = [tf.zeros_like(var) for var in meta_model.trainable_variables]

        for (x_supp, y_supp), (x_query, y_query) in tasks:
            fast_weights = adapt_weights(meta_model, x_supp, y_supp, inner_lr)
            for _ in range(inner_steps - 1):
                fast_weights = adapt_weights(meta_model, x_supp, y_supp, inner_lr)

            with tf.GradientTape() as meta_tape:
                for var, val in zip(meta_model.trainable_variables, fast_weights):
                    var.assign(val)
                y_pred = meta_model(x_query)
                task_loss = meta_loss(y_query, y_pred)

            grads = meta_tape.gradient(task_loss, meta_model.trainable_variables)
            meta_grads = [g1 + g2 for g1, g2 in zip(meta_grads, grads)]

        averaged_grads = [g / num_tasks for g in meta_grads]
        meta_optimizer.learning_rate = lr_scheduler(epoch)
        meta_optimizer.apply_gradients(zip(averaged_grads, meta_model.trainable_variables))

        train_losses.append(task_loss.numpy())
        y_pred_scaled = meta_model.predict(X_train)
        val_loss = mean_squared_error(y_train, y_pred_scaled)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:
            print("Early stopping triggered")
            break

        if epoch % 10 == 0:
            print(f"Epoch {epoch} - Meta Loss: {task_loss.numpy():.6f}, Val Loss: {val_loss:.6f}")

    plt.figure(figsize=(4, 3))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss', linestyle='--')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("figs/q_vs_tw.png", dpi=200)
    plt.close()
    return meta_model

# Cross-validation
def train_and_evaluate(X_scaled, y_scaled, meta_lr=0.0003, inner_lr=0.05, epochs=100, num_tasks=5, k_shot=10, inner_steps=5):
    fold = 1
    best_val_loss = float('inf')
    best_model = None

    for train_idx, val_idx in kfold.split(X_scaled):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y_scaled[train_idx], y_scaled[val_idx]

        print(f"\nTraining Fold {fold}...")

        meta_model = train_maml(X_train, y_train, epochs=epochs, num_tasks=num_tasks,
                                k_shot=k_shot, inner_lr=inner_lr,
                                meta_lr=meta_lr, inner_steps=inner_steps)

        y_pred_scaled = meta_model.predict(X_val)
        y_pred = scaler_y.inverse_transform(y_pred_scaled)
        y_true = scaler_y.inverse_transform(y_val)

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        print(f"Fold {fold} Results:")
        print(f"RMSE: {rmse:.4f}, MAPE: {mape*100:.2f}%, R²: {r2:.4f}")

        if mse < best_val_loss:
            best_val_loss = mse
            best_model = meta_model
            best_model.save('Q_Predict.keras')
            print(f"Model saved for Fold {fold}")

        plt.figure(figsize=(4, 3))
        plt.scatter(y_true, y_pred, alpha=0.8, edgecolors='k')
        plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], color='red', linestyle='--')
        plt.xlabel('Actual Q-factor')
        plt.ylabel('Predicted Q-factor')
        plt.title(f'Fold {fold} - Actual vs Predicted')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("figs/q_vs_tw.png", dpi=200)
        plt.close()


        fold += 1

# New Hyperparameters
meta_lr = 0.0001
inner_lr = 0.005
epochs = 400
num_tasks = 6
k_shot = 20
inner_steps = 5

# Run
train_and_evaluate(X_scaled, y_scaled, meta_lr, inner_lr, epochs, num_tasks, k_shot, inner_steps)


# # In[3]:


# mu_0 = 4 * np.pi * 1e-7       # Permeability of free space (H/m)
# rho = 1.68e-8                 # Copper resistivity (Ohm·m)
# t_c = 35e-6                   # Copper thickness (m)
# C_P = 0                       # Neglected parasitic capacitance

# model = keras.models.load_model(r'/home/akatikhaneni/Desktop/khalifa/9.07_code_and_keras/Q_Predict._HPG.keras')


# Freq = float(input("Enter frequency (MHz): "))
# R_mm = float(input("Enter outer radius R (mm): "))

# Freq_Hz = Freq * 1e6
# omega = 2 * np.pi * Freq_Hz
# R_m = R_mm * 1e-3

# Tw_vals = np.linspace(0, R_mm, 100)  # Trace Width [mm]
# k_percent = 10

# all_predictions = []
# Q_max = -np.inf

# def compute_L_R_Q(R, Tw):
#     D = 2 * R
#     w = Tw
#     l_c = 2 * np.pi * D

#     # Self-inductance
#     L = mu_0 * D * (np.log(8 * D / (w + t_c)) - 2)

#     # DC resistance
#     R_dc = rho * l_c / (w * t_c)

#     # Skin depth
#     delta = np.sqrt(2 * rho / (omega * mu_0))
#     zeta = t_c / delta

#     # Skin effect correction
#     sinh2z = np.sinh(2 * zeta)
#     sin2z = np.sin(2 * zeta)
#     cosh2z = np.cosh(2 * zeta)
#     cos2z = np.cos(2 * zeta)

#     delta1 = (sinh2z + sin2z) / (cosh2z - cos2z)
#     delta2 = 2 * (sinh2z - sin2z) / (cosh2z + cos2z)

#     R_S = R_dc * zeta * (delta1 + 3 / delta2)

#     # Q-Factor (with C_P = 0)
#     Q = (omega * L) / R_S

#     return L, R_S, Q

# for tw_val in Tw_vals:
#     Tw_m = tw_val * 1e-3  # mm to m

#     try:
#         L, R_S, Q_phys = compute_L_R_Q(R_m, Tw_m)
#     except:
#         continue  # Skip problematic values

#     if Q_phys <= 0 or np.isnan(Q_phys) or np.isinf(Q_phys):
#         continue

#     input_features = np.array([[R_mm, R_mm - tw_val, Freq]])
#     input_scaled = scaler_x.transform(input_features)
#     Q_scaled = model.predict(input_scaled, verbose=0)
#     Q_ml = scaler_y.inverse_transform(Q_scaled)[0][0]

#     #Q_combined = (Q_ml + Q_phys) / 2
#     Q_combined = 0.6 * Q_phys + 0.4 * Q_ml

#     all_predictions.append((tw_val, Q_phys, Q_ml, Q_combined))

#     if Q_combined > Q_max:
#         Q_max = Q_combined
#         best_design = tw_val

# df = pd.DataFrame(all_predictions, columns=["Tw [mm]", "Q_phys", "Q_ML", "Q_combined"])
# df.to_csv("all_designs_physics_guided.csv", index=False)

# if 'best_design' in locals():
#     print(f"\nBest Design Parameters:")
#     print(f"Tw = {best_design:.4f} mm, Max Q = {Q_max:.4f}")
# else:
#     print("No valid design found. Please check input range/model.")

# threshold = Q_max * (1 - k_percent / 100)
# top_k_df = df[df["Q_combined"] >= threshold].copy()
# top_k_df.to_csv("top_k_percent_designs_physics_guided.csv", index=False)

# print(f"\nTop-{k_percent}% region contains {len(top_k_df)} candidates.")
# print(top_k_df.head())

# plt.figure(figsize=(4, 3))
# #plt.plot(df["Tw [mm]"], df["Q_phys"], label="Physics Q", linestyle='--', color='green')
# #plt.plot(df["Tw [mm]"], df["Q_ML"], label="ML Q", linestyle='--', color='red')
# plt.plot(df["Tw [mm]"], df["Q_combined"], label="Hybrid Q", marker='o', color='blue')
# plt.xlabel("Trace Width (Tw) [mm]")
# plt.ylabel("Q Factor")
# plt.title(f"Q Factor vs Tw (Top-{k_percent}% Highlighted)")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()


# # In[7]:


# mu_0 = 4 * np.pi * 1e-7       # Permeability of free space (H/m)
# rho = 1.68e-8                 # Copper resistivity (Ohm·m)
# t_c = 35e-6                   # Copper thickness (m)
# C_P = 0                       # Neglected parasitic capacitance

# model = keras.models.load_model(r'C:\Users\adith\Downloads\9.07_code_and_keras\Q_Predict_tissue.keras')


# Freq = float(input("Enter frequency (MHz): "))
# R_mm = float(input("Enter outer radius R (mm): "))

# Freq_Hz = Freq * 1e6
# omega = 2 * np.pi * Freq_Hz
# R_m = R_mm * 1e-3

# #Tw_vals = np.linspace(0, R_mm, 100)  # Trace Width [mm]
# Tw_vals = np.arange(0.25, R_mm, 0.1)
# k_percent = 1

# all_predictions = []
# Q_max = -np.inf

# for tw_val in Tw_vals:
#     Tw_m = tw_val * 1e-3  # mm to m

#     input_features = np.array([[R_mm, R_mm - tw_val, Freq]])
#     input_scaled = scaler_x.transform(input_features)

#     Q_scaled = model.predict(input_scaled, verbose=0)
#     Q_ml = scaler_y.inverse_transform(Q_scaled)[0][0]


#     all_predictions.append((tw_val, Q_ml))

#     if Q_ml > Q_max:
#         Q_max = Q_ml
#         best_design = tw_val

# df = pd.DataFrame(all_predictions, columns=["Tw [mm]","Q_ML"])
# df.to_csv("all_designs_physics_guided.csv", index=False)

# if 'best_design' in locals():
#     print(f"\nBest Design Parameters:")
#     print(f"Tw = {best_design:.4f} mm, Max Q = {Q_max:.4f}, Inner R[mm] = {(R_mm - best_design):.4f}")
# else:
#     print("No valid design found. Please check input range/model.")

# threshold = Q_max * (1 - k_percent / 100)
# top_k_df = df[df["Q_ML"] >= threshold].copy()
# top_k_df.to_csv("top_k_percent_designs_physics_guided.csv", index=False)

# print(f"\nTop-{k_percent}% region contains {len(top_k_df)} candidates.")
# print(top_k_df.head())

# plt.figure(figsize=(4, 3))
# #plt.plot(df["Tw [mm]"], df["Q_phys"], label="Physics Q", linestyle='--', color='green')
# #plt.plot(df["Tw [mm]"], df["Q_ML"], label="ML Q", linestyle='--', color='red')
# plt.plot(df["Tw [mm]"], df["Q_ML"], label="Q Machine Learning", marker='o', color='blue')
# plt.xlabel("Trace Width (Tw) [mm]")
# plt.ylabel("Q Factor")
# plt.title(f"Q Factor vs Tw (Top-{k_percent}% Highlighted)")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()



# In[8]:


# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from tensorflow import keras
# from sklearn.preprocessing import StandardScaler

# # --- 常量定义 ---
# mu_0 = 4 * np.pi * 1e-7       # Permeability of free space (H/m)
# rho = 1.68e-8                 # Copper resistivity (Ohm·m)
# t_c = 35e-6                   # Copper thickness (m)
# C_P = 0                       # Neglected parasitic capacitance

# # --- 加载模型和Scaler ---
# model = keras.models.load_model(r'C:\Users\adith\Downloads\9.07_code_and_keras\Q_Predict_tissue.keras')


# # --- 读取输入文件 ---
# input_df = pd.read_csv(r'/home/users/UFAD/akatikhaneni/Desktop/NIT_Work/coil_optimization_fall25/combined_coil_air_data.csv')
# unique_df = input_df.drop_duplicates(subset=["Freq [MHz]", "Outer R [mm]"])
# results = []

# for idx, row in unique_df.iterrows():
#     Freq = row["Freq [MHz]"]
#     R_mm = row["Outer R [mm]"]
#     Freq_Hz = Freq * 1e6
#     omega = 2 * np.pi * Freq_Hz
#     R_m = R_mm * 1e-3

#     Tw_vals = np.arange(0.25, R_mm, 0.1)  # Trace width 候选值
#     Q_max = -np.inf
#     best_tw = None

#     for tw_val in Tw_vals:
#         inner_r_mm = R_mm - tw_val
#         input_features = np.array([[R_mm, inner_r_mm, Freq]])
#         input_scaled = scaler_x.transform(input_features)
#         Q_scaled = model.predict(input_scaled, verbose=0)
#         Q_ml = scaler_y.inverse_transform(Q_scaled)[0][0]

#         if Q_ml > Q_max:
#             Q_max = Q_ml
#             best_tw = tw_val

#     if best_tw is not None:
#         results.append({
#             "Frequency (MHz)": Freq,
#             "Outer R (mm)": R_mm,
#             "Best Q": Q_max,
#             "Best Inner R (mm)": R_mm - best_tw,
#             "Best Trace Width (mm)": best_tw
#         })

# # --- 保存输出结果 ---
# result_df = pd.DataFrame(results)
# result_df.to_csv(r'C:\Users\adith\OneDrive\Desktop\khalifa\coil_optimization\ML_predictions.csv', index=False)
# print(" 所有设计完成，结果保存在 best_designs.csv")

