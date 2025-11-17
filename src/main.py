# ============================================================================
# Reconhecimento de resíduos usando CNN (TensorFlow / Keras)
# Aluno: João Vitor Pires de Souza
# RA: 2023014293
# ============================================================================

import tensorflow as tf   # Importa o TensorFlow, biblioteca que carrega e executa o modelo de IA.
import cv2               # Importa o OpenCV, responsável por capturar a webcam e manipular imagens.
import numpy as np       # Importa o NumPy, usado para cálculos numéricos e vetoriais.

# Define o caminho (endereço) do arquivo do modelo já treinado (.h5) criado no Teachable Machine.
model_path = r"C:/Desenvolvimento/RedeConvolucional/src/meu_modelo.h5"

# Exibe no terminal que o modelo está sendo carregado.
print("🧠 Carregando modelo treinado...")

# Carrega o modelo do disco para a memória RAM utilizando o TensorFlow/Keras.
model = tf.keras.models.load_model(model_path)

# Exibe mensagem confirmando que o carregamento foi concluído.
print("✅ Modelo carregado com sucesso!\n")

# Altura de imagem que o modelo espera receber.
img_height = 224

# Largura de imagem que o modelo espera receber.
img_width = 224

# Lista com os nomes das classes, na mesma ordem que foram treinadas.
# Cada índice representa uma categoria do lixo.
class_names = ["Organico", "Vidro", "Metal", "Papel", "Plastico"]

# Mensagem inicial informando que o sistema vai usar a webcam.
print("🎥 Iniciando reconhecimento em tempo real...")

# Informa como fechar o programa (pressionando ESC).
print("Pressione [ESC] para encerrar.\n")

# Cria o objeto que acessa a webcam.
# O número 1 indica qual câmera usar (0 normally é a do notebook, 1 é o Iriun).
cap = cv2.VideoCapture(1)

# Verifica se a webcam foi aberta corretamente.
if not cap.isOpened():
    # Caso não tenha conseguido abrir, mostra erro para o usuário.
    print("❌ Erro: não foi possível acessar a webcam. Verifique o Iriun.")
    exit()  # Encerra o programa imediatamente.

# Inicia um loop infinito para ler continuamente as imagens da webcam.
while True:
    # 'ret' indica se a captura aconteceu corretamente.
    # 'frame' é a imagem capturada da câmera.
    ret, frame = cap.read()

    # Caso a captura falhe, exibe erro e termina o loop.
    if not ret:
        print("❌ Erro ao capturar imagem da webcam.")
        break

    # Redimensiona a imagem (da webcam) para o tamanho que o modelo aceita.
    img = cv2.resize(frame, (img_width, img_height))

    # Converte os valores de 0–255 para 0–1 (normalização).
    img = img.astype("float32") / 255.0

    # Adiciona mais uma dimensão no início (necessário para o modelo).
    # O modelo espera algo como (1, 224, 224, 3).
    img_array = tf.expand_dims(img, 0)

    # Pede para o modelo classificar a imagem já processada.
    # O "[0]" no final pega apenas o vetor de classes.
    prediction = model.predict(img_array, verbose=0)[0]

    # Acha o índice com maior probabilidade dentro do vetor retornado.
    class_index = np.argmax(prediction)

    # Obtém o nome da classe baseado no índice encontrado.
    label = class_names[class_index]

    # Calcula a confiança (probabilidade) da classe escolhida.
    confidence = float(prediction[class_index]) * 100

    # Cria um dicionário associando cores diferentes para cada classe.
    # Cada cor usa o formato (Azul, Verde, Vermelho).
    colors = {
        "Organico":  (0, 0, 255),    # vermelho
        "Vidro":     (0, 255, 255),  # amarelo
        "Metal":     (255, 255, 0),  # ciano
        "Papel":     (255, 0, 0),    # azul
        "Plastico":  (0, 255, 0)     # verde
    }

    # Define a cor correspondente à classe prevista.
    color = colors[label]

    # Desenha uma borda colorida ao redor do vídeo.
    cv2.rectangle(
        frame, 
        (20, 20), 
        (frame.shape[1]-20, frame.shape[0]-20), 
        color, 
        4
    )

    # Prepara o texto que será escrito na tela (classe + porcentagem).
    texto = f"{label.upper()} ({confidence:.2f}%)"

    # Escreve o texto na tela, próximo ao canto superior esquerdo.
    cv2.putText(
        frame, 
        texto, 
        (40, 70), 
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3, 
        color,    # cor do texto
        3,        # espessura
        cv2.LINE_AA  # suavização da borda do texto
    )

    # Exibe o vídeo com o retângulo e o texto desenhados.
    cv2.imshow("Classificação em tempo real - Pressione [ESC] para sair", frame)

    # Lê o teclado a cada quadro.
    # Se a tecla apertada for ESC (código 27), encerra o loop.
    if cv2.waitKey(1) & 0xFF == 27:
        print("\nEncerrando reconhecimento...")
        break

# Quando o loop termina, libera a webcam para outros programas.
cap.release()

# Fecha todas as janelas abertas pelo OpenCV.
cv2.destroyAllWindows()
