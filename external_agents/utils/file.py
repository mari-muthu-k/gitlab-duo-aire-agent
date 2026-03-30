def read_file(file_path)->str:
    contents = ""
    try:
        with open(file_path, 'r',encoding="utf-8") as file:
         contents = file.read()
    except UnicodeDecodeError:
        print("UTF-8 decoding failed")
        with open(file_path, encoding="latin1") as f:
            contents = f.read()
    finally:
        if contents == "":
            raise Exception("File cannot be read. Please check the file path and encoding.")
    return contents