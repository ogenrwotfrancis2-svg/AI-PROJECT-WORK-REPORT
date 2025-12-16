import sys
try:
    import PyPDF2
    pdf_reader = PyPDF2.PdfReader(open("CSC2108 Artificial Intelligence - Final Exam_ (project-based).pdf", "rb"))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    print(text)
except ImportError:
    try:
        import pypdf
        pdf_reader = pypdf.PdfReader(open("CSC2108 Artificial Intelligence - Final Exam_ (project-based).pdf", "rb"))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        print(text)
    except ImportError:
        print("Please install PyPDF2 or pypdf: pip install PyPDF2")
        sys.exit(1)

