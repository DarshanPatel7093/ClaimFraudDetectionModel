# ============================================
# MEDICAL BILL FRAUD DETECTION - OCR & DATA EXTRACTION
# Part 3: Extract data from uploaded bills (Image/PDF)
# Python 3.12 Compatible
# ============================================

import os
import google.generativeai as genai
from PIL import Image
import json
import traceback

# Configure your Gemini API key here
API_KEY = "AIzaSyBoFb4jlL43ejMQmTr39n_Pk5FnomYaHDk" 
genai.configure(api_key=API_KEY)

class BillProcessor:
    """OCR Engine for medical bills using Gemini API"""
    
    def __init__(self, tesseract_path=None):
        """
        Initialize the processor (tesseract_path is kept for backward compatibility but not used)
        """
        self.model = genai.GenerativeModel('gemini-flash-latest')
        print("✅ Gemini API initialized successfully")

    def process(self, file_path):
        """Process bill file and extract data using Gemini"""
        
        print("\n" + "="*70)
        print("📄 PROCESSING MEDICAL BILL")
        print("="*70)
        
        try:
            if not os.path.exists(file_path):
                return {
                    'success': False,
                    'error': f'File not found: {file_path}'
                }

            # Prepare the file for Gemini
            file_ext = file_path.lower().split('.')[-1]
            mime_type = 'image/jpeg' # Default
            
            if file_ext == 'pdf':
                mime_type = 'application/pdf'
            elif file_ext == 'png':
                mime_type = 'image/png'
            elif file_ext in ['jpg', 'jpeg']:
                mime_type = 'image/jpeg'
                
            print(f"Sending file to Gemini: {file_path} ({mime_type})")

            # Upload the file to Gemini
            myfile = genai.upload_file(file_path, mime_type=mime_type)
            print(f"{myfile=}")

            # Create the prompt
            prompt = """
            Extract the following details from the medical bill image/PDF and return them in a strict JSON format.
            Do not include any explanation, just the JSON.

            JSON Structure:
            {
                "patient_id": "string",
                "age": integer (default 0 if missing),
                "gender": "string" (Male/Female/Unknown),
                "diagnosis": "string",
                "severity": "string" (low/medium/high based on diagnosis),
                "admit_date": "YYYY-MM-DD",
                "discharge_date": "YYYY-MM-DD",
                "duration_days": integer,
                "medicines": "string" (comma separated names),
                "medicines_cost": float,
                "tests": "string" (comma separated names),
                "tests_cost": float,
                "procedures": "string" (comma separated names),
                "procedures_cost": float,
                "consultation_charges": float (doctor/consultant fees),
                "room_charges": float (room/bed/nursing charges),
                "other_charges": float (consumables, tax, miscellaneous),
                "total_amount": float,
                "extracted_text": "string" (summary of text found)
            }
            """

            # Generate content
            result = self.model.generate_content([myfile, prompt])
            
            # Parse the response
            response_text = result.text
            
            # Clean up potential markdown formatting (```json ... ```)
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0].strip()
            
            extracted_data = json.loads(response_text)
            
            print("\n2️⃣ Extracting structured data...")
            print("✅ Data extraction complete!")

            print("\n" + "="*70)
            print("📋 EXTRACTED BILL DATA")
            print("="*70)
            for key, value in extracted_data.items():
                if key != 'extracted_text':
                    print(f"{key:20s}: {value}")

            return {
                'success': True,
                'data': extracted_data,
                'raw_text': extracted_data.get('extracted_text', '')
            }

        except Exception as e:
            print(f"❌ Error processing bill: {e}")
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e)
            }

if __name__ == "__main__":
    processor = BillProcessor()
    
    print("="*70)
    print("🏥 MEDICAL BILL OCR & EXTRACTION TEST")
    print("="*70)
    
    # Test with a sample file if it exists
    test_dir = "test-files"
    if os.path.exists(test_dir):
        files = os.listdir(test_dir)
        if files:
            test_file = os.path.join(test_dir, files[0])
            print(f"Testing with: {test_file}")
            processor.process(test_file)
        else:
            print("No test files found in 'test-files'.")
    else:
        print("'test-files' directory not found.")