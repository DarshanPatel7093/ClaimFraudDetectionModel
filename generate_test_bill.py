from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import os

def create_sample_bill():
    output_dir = "test-files"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    file_path = os.path.join(output_dir, "sample_bill.pdf")
    
    c = canvas.Canvas(file_path, pagesize=A4)
    width, height = A4
    
    # Header
    c.setFont("Helvetica-Bold", 20)
    c.drawCentredString(width/2, height - 50, "CITY HORIZON HOSPITAL")
    c.setFont("Helvetica", 10)
    c.drawCentredString(width/2, height - 70, "123 Medical Drive, Health City, HC 56789")
    c.drawCentredString(width/2, height - 85, "Ph: 011-23456789 | Email: info@cityhorizon.com")
    
    c.line(50, height - 100, width - 50, height - 100)
    
    # Patient Details
    y = height - 140
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "INPATIENT BILL")
    
    y -= 30
    c.setFont("Helvetica", 12)
    c.drawString(50, y, "Patient Details:")
    c.line(50, y-5, 150, y-5)
    
    y -= 25
    c.setFont("Helvetica", 11)
    # Left Column
    c.drawString(50, y, "Patient ID:")
    c.drawString(130, y, "PAT12345")
    
    y -= 20
    c.drawString(50, y, "Patient Name:")
    c.drawString(130, y, "John Doe")
    
    y -= 20
    c.drawString(50, y, "Age / Gender:")
    c.drawString(130, y, "45 Years / Male")
    
    y -= 20
    c.drawString(50, y, "Diagnosis:")
    c.drawString(130, y, "Diabetes")
    
    # Right Column (Admission Details)
    y_right = height - 195
    c.drawString(300, y_right, "Bill No:")
    c.drawString(400, y_right, "INV-2024-001")
    
    y_right -= 20
    c.drawString(300, y_right, "Date Admitted:")
    c.drawString(400, y_right, "15/01/2024")
    
    y_right -= 20
    c.drawString(300, y_right, "Date Discharged:")
    c.drawString(400, y_right, "18/01/2024")
    
    # Bill Items
    y = y - 40
    c.line(50, y, width - 50, y)
    y -= 20
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "Description")
    c.drawString(450, y, "Amount (Rs.)")
    y -= 10
    c.line(50, y, width - 50, y)
    
    # Items
    c.setFont("Helvetica", 11)
    
    items = [
        ("Consultation Charges", "1500.00"),
        ("Medicines:", ""),
        ("  - Metformin", "500.00"),
        ("  - Insulin", "1200.00"),
        ("Laboratory Tests:", ""),
        ("  - Blood Sugar Test", "600.00"),
    ]
    
    y -= 25
    for desc, amount in items:
        c.drawString(50, y, desc)
        if amount:
            c.drawString(450, y, amount)
        y -= 20
        
    c.line(50, y, width - 50, y)
    
    # Total
    y -= 30
    c.setFont("Helvetica-Bold", 12)
    c.drawString(300, y, "Total Amount:")
    c.drawString(450, y, "Rs. 3800.00")
    
    # Footer
    c.setFont("Helvetica-Oblique", 9)
    c.drawCentredString(width/2, 50, "This is a computer generated invoice and does not require a signature.")
    
    c.save()
    print(f"PDF created successfully at: {file_path}")

if __name__ == "__main__":
    create_sample_bill()
