# ============================================
# MEDICAL BILL FRAUD DETECTION - DEEP LEARNING MODEL
# Part 2: CNN + DNN Hybrid Model for Fraud & Eligibility Detection
# ============================================

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json

class FraudDetectionModel:
    """Deep Learning Model for Fraud Detection and Eligibility Checking"""
    
    def __init__(self):
        self.fraud_model = None
        self.eligibility_model = None
        self.scaler = StandardScaler()
        self.diagnosis_encoder = LabelEncoder()
        self.gender_encoder = LabelEncoder()
        self.severity_encoder = LabelEncoder()
        
        # Store mappings
        self.item_price_map = {}
        self.diagnosis_treatment_map = {}
        
    def load_and_prepare_data(self, excel_file):
        """Load and prepare data from Excel"""
        print("📂 Loading dataset from Excel...")
        
        # Load both sheets
        df_claims = pd.read_excel(excel_file, sheet_name='Claims')
        df_items = pd.read_excel(excel_file, sheet_name='Items_Database')
        
        print(f"✅ Loaded {len(df_claims)} claims and {len(df_items)} items")
        
        # Store item price mappings
        for _, row in df_items.iterrows():
            self.item_price_map[row['item_name']] = {
                'min': row['min_price'],
                'max': row['max_price'],
                'avg': row['avg_price'],
                'category': row['category']
            }
        
        return df_claims, df_items
    
    def engineer_features(self, df):
        """Create advanced features for deep learning"""
        print("🔧 Engineering features...")
        
        df_processed = df.copy()
        
        # Encode categorical variables
        df_processed['diagnosis_encoded'] = self.diagnosis_encoder.fit_transform(df['diagnosis'])
        df_processed['gender_encoded'] = self.gender_encoder.fit_transform(df['gender'])
        df_processed['severity_encoded'] = self.severity_encoder.fit_transform(df['severity'])
        
        # Numerical features
        df_processed['age_normalized'] = df['age'] / 100
        df_processed['amount_log'] = np.log1p(df['total_amount'])
        df_processed['amount_per_day'] = df['total_amount'] / (df['duration_days'] + 1)
        
        # Custom ratios
        df_processed['medicine_ratio'] = df['medicines_cost'] / (df['total_amount'] + 1)
        df_processed['test_ratio'] = df['tests_cost'] / (df['total_amount'] + 1)
        df_processed['procedure_ratio'] = df['procedures_cost'] / (df['total_amount'] + 1)
        df_processed['consultation_ratio'] = df['consultation_charges'] / (df['total_amount'] + 1)
        df_processed['room_ratio'] = df['room_charges'] / (df['total_amount'] + 1)
        df_processed['other_ratio'] = df['other_charges'] / (df['total_amount'] + 1)
        
        # Count features
        df_processed['num_medicines'] = df['medicines'].apply(lambda x: len(str(x).split(', ')) if pd.notna(x) else 0)
        df_processed['num_tests'] = df['tests'].apply(lambda x: len(str(x).split(', ')) if pd.notna(x) else 0)
        df_processed['num_procedures'] = df['procedures'].apply(lambda x: len(str(x).split(', ')) if pd.notna(x) else 0)
        
        # Price deviation features
        df_processed['amount_zscore'] = (df['total_amount'] - df['total_amount'].mean()) / df['total_amount'].std()
        df_processed['is_high_amount'] = (df['total_amount'] > df['total_amount'].quantile(0.75)).astype(int)
        
        # Duration features
        df_processed['is_long_stay'] = (df['duration_days'] > 7).astype(int)
        df_processed['duration_squared'] = df['duration_days'] ** 2
        
        # Interaction features
        df_processed['age_amount_interaction'] = df_processed['age_normalized'] * df_processed['amount_log']
        df_processed['severity_amount_interaction'] = df_processed['severity_encoded'] * df_processed['amount_log']
        
        return df_processed
    
    def build_fraud_detection_model(self, input_dim):
        """Build CNN + DNN hybrid model for fraud detection"""
        
        # Input layer
        inputs = layers.Input(shape=(input_dim,))
        
        # Reshape for CNN
        x = layers.Reshape((input_dim, 1))(inputs)
        
        # CNN branch
        conv1 = layers.Conv1D(64, 3, activation='relu', padding='same')(x)
        conv1 = layers.BatchNormalization()(conv1)
        conv1 = layers.MaxPooling1D(2)(conv1)
        conv1 = layers.Dropout(0.3)(conv1)
        
        conv2 = layers.Conv1D(32, 3, activation='relu', padding='same')(conv1)
        conv2 = layers.BatchNormalization()(conv2)
        conv2 = layers.GlobalMaxPooling1D()(conv2)
        
        # DNN branch
        dense_branch = layers.Dense(128, activation='relu')(inputs)
        dense_branch = layers.BatchNormalization()(dense_branch)
        dense_branch = layers.Dropout(0.4)(dense_branch)
        
        # Concatenate CNN and DNN
        merged = layers.Concatenate()([conv2, dense_branch])
        
        # Deep layers
        x = layers.Dense(256, activation='relu')(merged)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(32, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        
        # Output
        outputs = layers.Dense(1, activation='sigmoid', name='fraud_output')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='FraudDetectionModel')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall(), 
                    keras.metrics.AUC(name='auc')]
        )
        
        return model
    
    def build_eligibility_model(self, input_dim):
        """Build model for eligibility prediction"""
        
        inputs = layers.Input(shape=(input_dim,))
        
        # Reshape for CNN
        x = layers.Reshape((input_dim, 1))(inputs)
        
        # CNN layers
        conv = layers.Conv1D(64, 3, activation='relu', padding='same')(x)
        conv = layers.BatchNormalization()(conv)
        conv = layers.MaxPooling1D(2)(conv)
        conv = layers.Conv1D(32, 3, activation='relu', padding='same')(conv)
        conv = layers.GlobalMaxPooling1D()(conv)
        
        # Dense layers
        x = layers.Dense(128, activation='relu')(conv)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Dense(32, activation='relu')(x)
        
        outputs = layers.Dense(1, activation='sigmoid', name='eligibility_output')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='EligibilityModel')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        return model
    
    def train(self, df, epochs=100, batch_size=32):
        """Train both fraud and eligibility models"""
        print("\n" + "="*70)
        print("🚀 TRAINING DEEP LEARNING MODELS")
        print("="*70)
        
        # Engineer features
        df_processed = self.engineer_features(df)
        
        # Select features for training
        feature_columns = [
            'diagnosis_encoded', 'gender_encoded', 'severity_encoded',
            'age_normalized', 'duration_days', 'amount_log', 'amount_per_day',
            'medicines_cost', 'tests_cost', 'procedures_cost', 
            'consultation_charges', 'room_charges', 'other_charges',
            'medicine_ratio', 'test_ratio', 'procedure_ratio', 
            'consultation_ratio', 'room_ratio', 'other_ratio',
            'num_medicines', 'num_tests', 'num_procedures',
            'amount_zscore', 'is_high_amount', 'is_long_stay',
            'duration_squared', 'age_amount_interaction', 'severity_amount_interaction'
        ]
        
        X = df_processed[feature_columns].values
        y_fraud = df_processed['is_fraud'].values
        y_eligible = df_processed['is_eligible'].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"\n📊 Dataset Statistics:")
        print(f"   Total samples: {len(X)}")
        print(f"   Features: {X.shape[1]}")
        print(f"   Fraud rate: {y_fraud.mean()*100:.1f}%")
        print(f"   Eligibility rate: {y_eligible.mean()*100:.1f}%")
        
        # Split data
        X_train, X_test, y_fraud_train, y_fraud_test, y_elig_train, y_elig_test = train_test_split(
            X_scaled, y_fraud, y_eligible,
            test_size=0.2,
            random_state=42,
            stratify=y_fraud
        )
        
        # Train Fraud Detection Model
        print("\n" + "="*70)
        print("🔍 Training Fraud Detection Model")
        print("="*70)
        
        self.fraud_model = self.build_fraud_detection_model(X.shape[1])
        print("\n📐 Fraud Model Architecture Created")
        # self.fraud_model.summary()
        
        # Callbacks
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=15, restore_best_weights=True
        )
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=7, min_lr=1e-7
        )
        
        # Class weights
        fraud_weight = len(y_fraud_train) / (2 * y_fraud_train.sum())
        class_weight_fraud = {0: 1.0, 1: fraud_weight}
        
        print(f"\n⚖️  Class weights: {class_weight_fraud}")
        print("\n🏋️  Training Fraud Model...")
        
        history_fraud = self.fraud_model.fit(
            X_train, y_fraud_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stop, reduce_lr],
            class_weight=class_weight_fraud,
            verbose=1
        )
        
        # Evaluate fraud model
        fraud_results = self.fraud_model.evaluate(X_test, y_fraud_test, verbose=0)
        y_fraud_pred_proba = self.fraud_model.predict(X_test, verbose=0).flatten()
        y_fraud_pred = (y_fraud_pred_proba > 0.5).astype(int)
        
        print("\n" + "="*70)
        print("📊 FRAUD DETECTION MODEL PERFORMANCE")
        print("="*70)
        print(f"✓ Accuracy:  {fraud_results[1]:.4f}")
        print(f"✓ Precision: {fraud_results[2]:.4f}")
        print(f"✓ Recall:    {fraud_results[3]:.4f}")
        print(f"✓ AUC:       {fraud_results[4]:.4f}")
        print("\n" + classification_report(y_fraud_test, y_fraud_pred, 
                                          target_names=['Legitimate', 'Fraud']))
        
        # Train Eligibility Model
        print("\n" + "="*70)
        print("✅ Training Eligibility Prediction Model")
        print("="*70)
        
        self.eligibility_model = self.build_eligibility_model(X.shape[1])
        print("\n📐 Eligibility Model Architecture Created")
        # self.eligibility_model.summary()
        
        # Class weights for eligibility
        elig_weight = len(y_elig_train) / (2 * y_elig_train.sum())
        class_weight_elig = {0: 1.0, 1: elig_weight}
        
        print(f"\n⚖️  Class weights: {class_weight_elig}")
        print("\n🏋️  Training Eligibility Model...")
        
        history_elig = self.eligibility_model.fit(
            X_train, y_elig_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=[early_stop, reduce_lr],
            class_weight=class_weight_elig,
            verbose=1
        )
        
        # Evaluate eligibility model
        elig_results = self.eligibility_model.evaluate(X_test, y_elig_test, verbose=0)
        y_elig_pred_proba = self.eligibility_model.predict(X_test, verbose=0).flatten()
        y_elig_pred = (y_elig_pred_proba > 0.5).astype(int)
        
        print("\n" + "="*70)
        print("📊 ELIGIBILITY MODEL PERFORMANCE")
        print("="*70)
        print(f"✓ Accuracy:  {elig_results[1]:.4f}")
        print(f"✓ Precision: {elig_results[2]:.4f}")
        print(f"✓ Recall:    {elig_results[3]:.4f}")
        print("\n" + classification_report(y_elig_test, y_elig_pred, 
                                          target_names=['Not Eligible', 'Eligible']))
        
        # Prepare features
        # ...
        
    def _plot_results(self, history_fraud, history_elig, 
                      y_fraud_test, y_fraud_pred, y_fraud_proba,
                      y_elig_test, y_elig_pred, y_elig_proba):
        """Plot training results - Disabled for stability"""
        print("📊 Skipping plots to avoid display issues.")
        pass
        
        print("\n✅ Training completed successfully!")
        
    def _plot_results(self, history_fraud, history_elig, 
                      y_fraud_test, y_fraud_pred, y_fraud_proba,
                      y_elig_test, y_elig_pred, y_elig_proba):
        """Plot training results"""
        
        fig = plt.figure(figsize=(20, 12))
        
        # Fraud model - Accuracy
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(history_fraud.history['accuracy'], label='Train')
        ax1.plot(history_fraud.history['val_accuracy'], label='Val')
        ax1.set_title('Fraud Model - Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Fraud model - Loss
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(history_fraud.history['loss'], label='Train')
        ax2.plot(history_fraud.history['val_loss'], label='Val')
        ax2.set_title('Fraud Model - Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Fraud model - Confusion Matrix
        ax3 = plt.subplot(3, 3, 3)
        cm_fraud = confusion_matrix(y_fraud_test, y_fraud_pred)
        sns.heatmap(cm_fraud, annot=True, fmt='d', cmap='Blues', ax=ax3,
                   xticklabels=['Legitimate', 'Fraud'],
                   yticklabels=['Legitimate', 'Fraud'])
        ax3.set_title('Fraud Model - Confusion Matrix')
        
        # Eligibility model - Accuracy
        ax4 = plt.subplot(3, 3, 4)
        ax4.plot(history_elig.history['accuracy'], label='Train')
        ax4.plot(history_elig.history['val_accuracy'], label='Val')
        ax4.set_title('Eligibility Model - Accuracy')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Accuracy')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Eligibility model - Loss
        ax5 = plt.subplot(3, 3, 5)
        ax5.plot(history_elig.history['loss'], label='Train')
        ax5.plot(history_elig.history['val_loss'], label='Val')
        ax5.set_title('Eligibility Model - Loss')
        ax5.set_xlabel('Epoch')
        ax5.set_ylabel('Loss')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # Eligibility model - Confusion Matrix
        ax6 = plt.subplot(3, 3, 6)
        cm_elig = confusion_matrix(y_elig_test, y_elig_pred)
        sns.heatmap(cm_elig, annot=True, fmt='d', cmap='Greens', ax=ax6,
                   xticklabels=['Not Eligible', 'Eligible'],
                   yticklabels=['Not Eligible', 'Eligible'])
        ax6.set_title('Eligibility Model - Confusion Matrix')
        
        # Prediction distributions
        ax7 = plt.subplot(3, 3, 7)
        ax7.hist(y_fraud_proba[y_fraud_test==0], bins=50, alpha=0.6, label='Legitimate', color='blue')
        ax7.hist(y_fraud_proba[y_fraud_test==1], bins=50, alpha=0.6, label='Fraud', color='red')
        ax7.axvline(0.5, color='black', linestyle='--')
        ax7.set_title('Fraud Prediction Distribution')
        ax7.set_xlabel('Probability')
        ax7.legend()
        
        ax8 = plt.subplot(3, 3, 8)
        ax8.hist(y_elig_proba[y_elig_test==0], bins=50, alpha=0.6, label='Not Eligible', color='orange')
        ax8.hist(y_elig_proba[y_elig_test==1], bins=50, alpha=0.6, label='Eligible', color='green')
        ax8.axvline(0.5, color='black', linestyle='--')
        ax8.set_title('Eligibility Prediction Distribution')
        ax8.set_xlabel('Probability')
        ax8.legend()
        
        plt.tight_layout()
        plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("📊 Performance plots saved to 'model_performance.png'")
    
    def save_models(self, fraud_path='fraud_model.h5', elig_path='eligibility_model.h5'):
        """Save trained models and encoders"""
        
        # Save Keras models
        self.fraud_model.save(fraud_path)
        self.eligibility_model.save(elig_path)
        
        # Save encoders and scaler
        with open('model_artifacts.pkl', 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'diagnosis_encoder': self.diagnosis_encoder,
                'gender_encoder': self.gender_encoder,
                'severity_encoder': self.severity_encoder,
                'item_price_map': self.item_price_map
            }, f)
        
        print(f"\n✅ Models saved:")
        print(f"   - {fraud_path}")
        print(f"   - {elig_path}")
        print(f"   - model_artifacts.pkl")
    
    def load_models(self, fraud_path='fraud_model.h5', elig_path='eligibility_model.h5'):
        """Load trained models"""
        
        self.fraud_model = keras.models.load_model(fraud_path)
        self.eligibility_model = keras.models.load_model(elig_path)
        
        with open('model_artifacts.pkl', 'rb') as f:
            artifacts = pickle.load(f)
            self.scaler = artifacts['scaler']
            self.diagnosis_encoder = artifacts['diagnosis_encoder']
            self.gender_encoder = artifacts['gender_encoder']
            self.severity_encoder = artifacts['severity_encoder']
            self.item_price_map = artifacts['item_price_map']
        
        print("✅ Models loaded successfully!")

# ============================================
# MAIN TRAINING SCRIPT
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("🏥 MEDICAL BILL FRAUD DETECTION - MODEL TRAINING")
    print("="*70)
    
    # Initialize model
    model = FraudDetectionModel()
    
    # Load data
    df_claims, df_items = model.load_and_prepare_data('Model/medical_claims_dataset.xlsx')
    
    # Train models
    model.train(df_claims, epochs=100, batch_size=32)
    
    # Save models
    model.save_models()
    
    print("\n" + "="*70)
    print("✅ MODEL TRAINING COMPLETED!")
    print("="*70)