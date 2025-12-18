import pyodbc
from datetime import datetime

# ====== CẤU HÌNH KẾT NỐI SQL SERVER ======
conn_str = (
    r"Driver={SQL Server};"
    r"Server=MSI\SQLEXPRESS;"       
    r"Database=ParkingDB;"        
    r"Trusted_Connection=yes;"
)

def connect_db():
    return pyodbc.connect(conn_str)

# ====== TỰ TẠO BẢNG NẾU CHƯA CÓ ======
def init_database():
    conn = pyodbc.connect(conn_str)
    cursor = conn.cursor()

    cursor.execute("""
        IF NOT EXISTS (SELECT * FROM sys.objects WHERE name = 'Plates' AND type = 'U')
        CREATE TABLE Plates (
            ID INT IDENTITY(1,1) PRIMARY KEY,
            PlateText NVARCHAR(50),
            DateIn DATE,
            TimeIn TIME,
            ImagePath NVARCHAR(255)
        )
    """)
    conn.commit()

    cursor.close()
    conn.close()


# ====== THÊM DỮ LIỆU BIỂN SỐ ======
def insert_plate(plate_text, image_path):
    conn = pyodbc.connect(conn_str)
    cursor = conn.cursor()

    now = datetime.now()
    date_in = now.strftime("%Y-%m-%d")
    time_in = now.strftime("%H:%M:%S")

    cursor.execute("""
        INSERT INTO Plates (PlateText, DateIn, TimeIn, ImagePath)
        VALUES (?, ?, ?, ?)
    """, (plate_text, date_in, time_in, image_path))

    conn.commit()
    cursor.close()
    conn.close()


# ====== LẤY LỊCH SỬ ======
def get_history():
    conn = pyodbc.connect(conn_str)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT ID, PlateText, DateIn, TimeIn, ImagePath
        FROM Plates
        ORDER BY ID DESC
    """)

    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return rows


# TỰ ĐỘNG TẠO BẢNG KHI IMPORT FILE
init_database()
