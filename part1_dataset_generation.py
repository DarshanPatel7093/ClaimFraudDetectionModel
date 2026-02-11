# ============================================
# MEDICAL BILL FRAUD DETECTION - DATASET GENERATOR
# Part 1: Generate Synthetic Training Data
# ============================================

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

class MedicalDatasetGenerator:
    """Generate synthetic medical bill dataset for training"""
    
    def __init__(self):
        self.medicines = {
            'paracetamol': {'min': 50, 'max': 300, 'category': 'painkiller'},
            'ibuprofen': {'min': 80, 'max': 400, 'category': 'painkiller'},
            'amoxicillin': {'min': 200, 'max': 800, 'category': 'antibiotic'},
            'azithromycin': {'min': 300, 'max': 1000, 'category': 'antibiotic'},
            'metformin': {'min': 150, 'max': 600, 'category': 'diabetes'},
            'insulin': {'min': 800, 'max': 3000, 'category': 'diabetes'},
            'amlodipine': {'min': 150, 'max': 700, 'category': 'hypertension'},
            'lisinopril': {'min': 200, 'max': 800, 'category': 'hypertension'},
            'omeprazole': {'min': 100, 'max': 500, 'category': 'gastric'},
            'cetirizine': {'min': 50, 'max': 250, 'category': 'allergy'},
            'chloroquine': {'min': 200, 'max': 600, 'category': 'antimalarial'},
            'doxycycline': {'min': 150, 'max': 500, 'category': 'antibiotic'},
            'remdesivir': {'min': 2000, 'max': 5000, 'category': 'antiviral'},
            'aspirin': {'min': 50, 'max': 200, 'category': 'blood_thinner'},
            'atorvastatin': {'min': 300, 'max': 1200, 'category': 'cholesterol'},
        }
        
        self.tests = {
            'blood_test_complete': {'min': 500, 'max': 2000},
            'blood_sugar_test': {'min': 200, 'max': 800},
            'xray_chest': {'min': 1500, 'max': 5000},
            'xray_other': {'min': 2000, 'max': 6000},
            'ultrasound': {'min': 3000, 'max': 10000},
            'ct_scan': {'min': 15000, 'max': 50000},
            'mri_scan': {'min': 30000, 'max': 80000},
            'ecg': {'min': 800, 'max': 3000},
            'urine_test': {'min': 200, 'max': 800},
            'lipid_profile': {'min': 1000, 'max': 4000},
            'dengue_ns1': {'min': 1500, 'max': 4000},
            'malaria_antigen': {'min': 800, 'max': 2500},
            'typhoid_widal': {'min': 500, 'max': 1500},
            'rt_pcr': {'min': 1000, 'max': 3000},
            'troponin_i': {'min': 2000, 'max': 6000},
            'angiography': {'min': 15000, 'max': 45000},
        }
        
        self.procedures = {
            'consultation': {'min': 500, 'max': 3000},
            'specialist_consultation': {'min': 1500, 'max': 8000},
            'minor_surgery': {'min': 10000, 'max': 50000},
            'major_surgery': {'min': 50000, 'max': 300000},
            'physiotherapy_session': {'min': 1000, 'max': 5000},
            'dental_treatment': {'min': 2000, 'max': 15000},
            'emergency_care': {'min': 5000, 'max': 20000},
            'icu_charges': {'min': 10000, 'max': 30000}, # Per day
            'general_ward': {'min': 2000, 'max': 5000}, # Per day
            'ventilator_support': {'min': 15000, 'max': 40000}, # Per day
            'angioplasty': {'min': 100000, 'max': 250000},
        }
        
        self.diagnoses = {
            'fever': {
                'medicines': ['paracetamol', 'ibuprofen'],
                'tests': ['blood_test_complete'],
                'severity': 'low'
            },
            'bacterial_infection': {
                'medicines': ['amoxicillin', 'azithromycin'],
                'tests': ['blood_test_complete', 'urine_test'],
                'severity': 'medium'
            },
            'diabetes': {
                'medicines': ['metformin', 'insulin'],
                'tests': ['blood_sugar_test', 'lipid_profile'],
                'severity': 'high'
            },
            'hypertension': {
                'medicines': ['amlodipine', 'lisinopril'],
                'tests': ['ecg', 'blood_test_complete'],
                'severity': 'high'
            },
            'fracture': {
                'medicines': ['paracetamol', 'ibuprofen'],
                'tests': ['xray_other'],
                'procedures': ['minor_surgery'],
                'severity': 'high'
            },
            'gastritis': {
                'medicines': ['omeprazole'],
                'tests': ['blood_test_complete'],
                'severity': 'medium'
            },
            'allergy': {
                'medicines': ['cetirizine'],
                'tests': ['blood_test_complete'],
                'severity': 'low'
            },
            'dengue': {
                'medicines': ['paracetamol'],
                'tests': ['blood_test_complete', 'dengue_ns1'],
                'severity': 'medium'
            },
            'malaria': {
                'medicines': ['chloroquine', 'doxycycline'],
                'tests': ['blood_test_complete', 'malaria_antigen'],
                'severity': 'medium'
            },
            'typhoid': {
                'medicines': ['azithromycin', 'paracetamol'],
                'tests': ['blood_test_complete', 'typhoid_widal'],
                'severity': 'medium'
            },
            'covid_19': {
                'medicines': ['paracetamol', 'azithromycin', 'remdesivir'],
                'tests': ['rt_pcr', 'ct_scan', 'blood_test_complete'],
                'severity': 'high'
            },
            'heart_attack': {
                'medicines': ['aspirin', 'atorvastatin', 'clopidogrel'],
                'tests': ['ecg', 'troponin_i', 'angiography', 'lipid_profile'],
                'procedures': ['angioplasty', 'icu_charges'],
                'severity': 'high'
            }
        }
        
    def generate_patient_data(self, num_samples=200000):
        """Generate patient records"""
        data = []
        
        for i in range(num_samples):
            # Patient info
            patient_id = f"PAT{str(i+1000).zfill(6)}"
            age = random.randint(1, 90)
            gender = random.choice(['Male', 'Female'])
            
            # Select diagnosis
            diagnosis = random.choice(list(self.diagnoses.keys()))
            diagnosis_info = self.diagnoses[diagnosis]
            
            # Generate dates
            admit_date = datetime.now() - timedelta(days=random.randint(1, 365))
            duration_days = random.randint(1, 14)
            if diagnosis_info['severity'] == 'high':
                duration_days = random.randint(3, 21)
                
            discharge_date = admit_date + timedelta(days=duration_days)
            
            # Determine if this should be fraud (30% fraud rate)
            is_fraud = random.random() < 0.3
            
            # Generate bill items
            medicines_list = []
            medicines_cost = 0
            tests_list = []
            tests_cost = 0
            procedures_list = []
            procedures_cost = 0
            consultation_charges = 0
            room_charges = 0
            other_charges = 0
            
            # Add medicines
            if 'medicines' in diagnosis_info:
                for medicine in diagnosis_info['medicines']:
                    if random.random() < 0.7:  # 70% chance to prescribe
                        med_info = self.medicines.get(medicine, self.medicines['paracetamol'])
                        if is_fraud and random.random() < 0.5:
                            # Fraudulent: overpriced
                            price = random.uniform(med_info['max'] * 1.5, med_info['max'] * 3)
                        else:
                            # Legitimate
                            price = random.uniform(med_info['min'], med_info['max'])
                        
                        medicines_list.append(medicine)
                        medicines_cost += price
            
            # Add tests
            if 'tests' in diagnosis_info:
                for test in diagnosis_info['tests']:
                    if random.random() < 0.8:  # 80% chance to conduct
                        test_info = self.tests.get(test, self.tests['blood_test_complete'])
                        if is_fraud and random.random() < 0.5:
                            # Fraudulent: overpriced
                            price = random.uniform(test_info['max'] * 1.5, test_info['max'] * 2.5)
                        else:
                            # Legitimate
                            price = random.uniform(test_info['min'], test_info['max'])
                        
                        tests_list.append(test)
                        tests_cost += price
            
            # Add procedures
            if 'procedures' in diagnosis_info:
                for procedure in diagnosis_info['procedures']:
                    if random.random() < 0.6:
                        proc_info = self.procedures.get(procedure, self.procedures['consultation'])
                        # Skip room charges here, executed separately
                        if procedure in ['icu_charges', 'general_ward', 'ventilator_support']:
                            continue
                            
                        if is_fraud and random.random() < 0.5:
                            price = random.uniform(proc_info['max'] * 1.3, proc_info['max'] * 2)
                        else:
                            price = random.uniform(proc_info['min'], proc_info['max'])
                        
                        procedures_list.append(procedure)
                        procedures_cost += price
            
            # Consultation Charges
            consult_info = self.procedures['consultation']
            if diagnosis_info['severity'] == 'high':
                 consult_info = self.procedures['specialist_consultation']
                 
            num_consults = max(1, duration_days // 2)
            consultation_charges = num_consults * random.uniform(consult_info['min'], consult_info['max'])
            
            if is_fraud and random.random() < 0.4:
                consultation_charges *= random.uniform(1.5, 3.0)

            # Room Charges
            room_type = 'general_ward'
            if diagnosis_info['severity'] == 'high':
                room_type = 'icu_charges' if random.random() < 0.5 else 'general_ward'
            
            room_rate = random.uniform(self.procedures[room_type]['min'], self.procedures[room_type]['max'])
            room_charges = duration_days * room_rate
            
            if is_fraud and random.random() < 0.4:
                # Inflate days or rate
                room_charges *= random.uniform(1.5, 2.5)

            # Other Charges (Consumables, etc.)
            other_charges = (medicines_cost + tests_cost + procedures_cost) * random.uniform(0.05, 0.15)
            if is_fraud and random.random() < 0.4:
                other_charges *= random.uniform(2.0, 5.0) # High miscellaneous packs

            
            # Add fraudulent items if fraud
            if is_fraud:
                fraud_type = random.choice(['unnecessary_test', 'fake_medicine', 'inflated_procedure', 'phantom_procedure'])
                
                if fraud_type == 'unnecessary_test':
                    # Add unnecessary expensive test
                    unnecessary = random.choice(['ct_scan', 'mri_scan', 'angiography'])
                    test_info = self.tests[unnecessary]
                    price = random.uniform(test_info['max'], test_info['max'] * 2)
                    tests_list.append(unnecessary)
                    tests_cost += price
                
                elif fraud_type == 'fake_medicine':
                    # Add expensive medicine not related to diagnosis
                    fake_med = random.choice(['remdesivir', 'insulin', 'atorvastatin'])
                    if fake_med not in medicines_list:
                        med_info = self.medicines[fake_med]
                        price = random.uniform(med_info['max'] * 2, med_info['max'] * 4)
                        medicines_list.append(fake_med)
                        medicines_cost += price
                
                elif fraud_type == 'inflated_procedure':
                    # Add unnecessary procedure
                    fake_proc = 'minor_surgery'
                    proc_info = self.procedures[fake_proc]
                    price = random.uniform(proc_info['max'] * 1.5, proc_info['max'] * 2.5)
                    procedures_list.append(fake_proc)
                    procedures_cost += price
            
            # Calculate total
            total_amount = medicines_cost + tests_cost + procedures_cost + consultation_charges + room_charges + other_charges
            
            # Determine eligibility
            # Eligible if: not fraud AND total < 500000 AND diagnosis-treatment match
            max_claim_limit = 500000 # Increased limit
            is_eligible = not is_fraud and total_amount <= max_claim_limit
            
            # Create record
            record = {
                'patient_id': patient_id,
                'age': age,
                'gender': gender,
                'diagnosis': diagnosis,
                'severity': diagnosis_info['severity'],
                'admit_date': admit_date.strftime('%Y-%m-%d'),
                'discharge_date': discharge_date.strftime('%Y-%m-%d'),
                'duration_days': duration_days,
                'medicines': ', '.join(medicines_list),
                'medicines_cost': round(medicines_cost, 2),
                'tests': ', '.join(tests_list),
                'tests_cost': round(tests_cost, 2),
                'procedures': ', '.join(procedures_list),
                'procedures_cost': round(procedures_cost, 2),
                'consultation_charges': round(consultation_charges, 2),
                'room_charges': round(room_charges, 2),
                'other_charges': round(other_charges, 2),
                'total_amount': round(total_amount, 2),
                'is_fraud': 1 if is_fraud else 0,
                'is_eligible': 1 if is_eligible else 0,
                'fraud_reason': self._get_fraud_reason(is_fraud, total_amount, medicines_list, tests_list, procedures_list, diagnosis_info) if is_fraud else 'legitimate'
            }
            
            data.append(record)
        
        return pd.DataFrame(data)
    
    def _get_fraud_reason(self, is_fraud, total, medicines, tests, procedures, diagnosis_info):
        """Determine fraud reason"""
        if not is_fraud:
            return 'legitimate'
        
        reasons = []
        
        # Check for unnecessary items
        expected_medicines = set(diagnosis_info.get('medicines', []))
        actual_medicines = set(medicines)
        if len(actual_medicines - expected_medicines) > 0:
            reasons.append('unnecessary_medicines')
        
        expected_tests = set(diagnosis_info.get('tests', []))
        actual_tests = set(tests)
        if len(actual_tests - expected_tests) > 0:
            reasons.append('unnecessary_tests')
        
        # Check for expensive items
        if 'ct_scan' in tests or 'mri_scan' in tests:
            if diagnosis_info['severity'] == 'low':
                reasons.append('expensive_unnecessary_scan')
        
        if total > 500000:
            reasons.append('amount_exceeds_limit')
        
        if not reasons:
            reasons.append('overpriced_items')
        
        return ', '.join(reasons)
    
    def generate_item_price_database(self):
        """Generate item-wise price database"""
        items_data = []
        
        # Medicines
        for name, info in self.medicines.items():
            items_data.append({
                'item_name': name,
                'category': 'medicine',
                'subcategory': info['category'],
                'min_price': info['min'],
                'max_price': info['max'],
                'avg_price': (info['min'] + info['max']) / 2,
                'unit': 'course'
            })
        
        # Tests
        for name, info in self.tests.items():
            items_data.append({
                'item_name': name,
                'category': 'test',
                'subcategory': 'diagnostic',
                'min_price': info['min'],
                'max_price': info['max'],
                'avg_price': (info['min'] + info['max']) / 2,
                'unit': 'test'
            })
        
        # Procedures
        for name, info in self.procedures.items():
            items_data.append({
                'item_name': name,
                'category': 'procedure',
                'subcategory': 'treatment',
                'min_price': info['min'],
                'max_price': info['max'],
                'avg_price': (info['min'] + info['max']) / 2,
                'unit': 'service'
            })
        
        return pd.DataFrame(items_data)
    
    def save_to_excel(self, df_claims, df_items, filename='Model/medical_claims_dataset.xlsx'):
        """Save to Excel with formatting"""
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            # Save claims data
            df_claims.to_excel(writer, sheet_name='Claims', index=False)
            
            # Save items database
            df_items.to_excel(writer, sheet_name='Items_Database', index=False)
            
            # Format
            workbook = writer.book
            
            # Format Claims sheet
            claims_sheet = workbook['Claims']
            for cell in claims_sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
                cell.alignment = Alignment(horizontal='center')
            
            # Format Items sheet
            items_sheet = workbook['Items_Database']
            for cell in items_sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
                cell.alignment = Alignment(horizontal='center')
        
        print(f"✅ Dataset saved to {filename}")

# ============================================
# GENERATE DATASET
# ============================================

if __name__ == "__main__":
    print("="*70)
    print("🏥 MEDICAL BILL FRAUD DETECTION - DATASET GENERATOR")
    print("="*70)
    
    generator = MedicalDatasetGenerator()
    
    print("\n📊 Generating patient claims data...")
    df_claims = generator.generate_patient_data(num_samples=200000)
    
    print(f"✅ Generated {len(df_claims)} patient records")
    print(f"   Fraud cases: {df_claims['is_fraud'].sum()} ({df_claims['is_fraud'].mean()*100:.1f}%)")
    print(f"   Eligible claims: {df_claims['is_eligible'].sum()} ({df_claims['is_eligible'].mean()*100:.1f}%)")
    
    print("\n📋 Generating item price database...")
    df_items = generator.generate_item_price_database()
    print(f"✅ Generated {len(df_items)} items")
    
    print("\n💾 Saving to Excel...")
    generator.save_to_excel(df_claims, df_items)
    
    print("\n📈 Dataset Statistics:")
    print("-"*70)
    print(f"Total Claims: {len(df_claims)}")
    print(f"Age Range: {df_claims['age'].min()} - {df_claims['age'].max()}")
    print(f"Amount Range: ₹{df_claims['total_amount'].min():.2f} - ₹{df_claims['total_amount'].max():.2f}")
    print(f"Average Amount: ₹{df_claims['total_amount'].mean():.2f}")
    print("\nDiagnosis Distribution:")
    print(df_claims['diagnosis'].value_counts())
    print("\n" + "="*70)
    print("✅ Dataset generation complete!")