from faster_whisper import WhisperModel
import ollama
import os

print("Carregando modelo Whisper...")

model = WhisperModel("base", device="cpu", compute_type="int8")

def transcrever_audio(caminho_audio):
    if not os.path.exists(caminho_audio):
        return "Arquivo não encontrado."

    segments, info = model.transcribe(caminho_audio)

    texto = ""
    for segment in segments:
        texto += segment.text + " "

    return texto.strip()

def resumir_texto(texto):
    prompt = f"""
Você é um assistente que resume textos.

Extraia os principais pontos-chave do texto abaixo:

{texto}
"""

    response = ollama.chat(
        model="phi3:mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]

if __name__ == "__main__":
    caminho = input("Digite o caminho do áudio (.mp3 ou .wav): ")

    print("\nTranscrevendo áudio...")
    texto = transcrever_audio(caminho)

    print("\nTRANSCRIÇÃO:\n")
    print(texto)

    print("\nGerando resumo com Ollama...\n")
    resumo = resumir_texto(texto)

    print("RESUMO FINAL:\n")
    print(resumo)
