import os
import cv2
import datetime
import mediapipe as mp
from flask import Flask, render_template, Response, jsonify, request

app = Flask(__name__)

# Configurações e Estados Globais
PASTA_CAPTURAS = "capturas"
gesto_atual = "nenhum"
maquina_ligada = False
historico_acoes = []
frame_atual = None

# Inicialização do MediaPipe Hands
mp_maos = mp.solutions.hands
mp_desenho = mp.solutions.drawing_utils
maos = mp_maos.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def eh_joinha(landmarks):
    # Polegar para cima (Y da ponta menor que os nós anteriores)
    polegar_para_cima = landmarks[4].y < landmarks[3].y and landmarks[3].y < landmarks[2].y
    
    # Demais dedos dobrados (Y da ponta maior que a articulação intermediária)
    indicador_dobrado = landmarks[8].y > landmarks[6].y 
    medio_dobrado = landmarks[12].y > landmarks[10].y
    anelar_dobrado = landmarks[16].y > landmarks[14].y
    mindinho_dobrado = landmarks[20].y > landmarks[18].y

    return polegar_para_cima and indicador_dobrado and medio_dobrado and anelar_dobrado and mindinho_dobrado

def eh_hang_loose(landmarks):
    # Polegar e Mindinho esticados para cima/lados
    polegar_aberto = landmarks[4].y < landmarks[3].y
    mindinho_aberto = landmarks[20].y < landmarks[18].y
    
    # Dedos centrais dobrados
    indicador_dobrado = landmarks[8].y > landmarks[6].y 
    medio_dobrado = landmarks[12].y > landmarks[10].y
    anelar_dobrado = landmarks[16].y > landmarks[14].y

    return polegar_aberto and mindinho_aberto and indicador_dobrado and medio_dobrado and anelar_dobrado

@app.route('/')
def home():
    return render_template('index.html')

def gerar_frames():
    global gesto_atual, frame_atual
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("[ERRO] Não foi possível acessar a webcam.")
        return
    
    try:
        while True:
            sucesso, frame = camera.read()
            if not sucesso: 
                break

            frame = cv2.flip(frame, 1)
            
            # Armazena uma cópia limpa (sem marcações) para o print do histórico
            frame_atual = frame.copy()

            # Processamento de IA
            imagem_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resultado = maos.process(imagem_rgb)

            gesto_atual = "nenhum"

            if resultado.multi_hand_landmarks:
                for mao in resultado.multi_hand_landmarks:
                    mp_desenho.draw_landmarks(frame, mao, mp_maos.HAND_CONNECTIONS)

                    if eh_joinha(mao.landmark):
                        gesto_atual = "Joinha"
                        cv2.putText(frame, "JOINHA DETECTADO!", (30, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                    elif eh_hang_loose(mao.landmark):
                        gesto_atual = "Hang Loose"
                        cv2.putText(frame, "HANG LOOSE DETECTADO!", (30, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            # Codifica e envia o frame para a página web
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                continue

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    finally:
        camera.release()

@app.route('/video_feed')
def video_feed():
    return Response(gerar_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/gesture_status')
def gesture_status():
    global maquina_ligada, historico_acoes, frame_atual
    
    usuario = request.args.get('user', 'Desconhecido')
    mudou = False
    acao_nome = ""

    # Máquina desliga ou liga baseado no estado atual
    if gesto_atual == "Joinha" and not maquina_ligada:
        maquina_ligada = True
        mudou = True
        acao_nome = "LIGAR"
    elif gesto_atual == "Hang Loose" and maquina_ligada:
        maquina_ligada = False
        mudou = True
        acao_nome = "DESLIGAR"

    if mudou:
        agora = datetime.datetime.now()
        horario_texto = agora.strftime("%H:%M:%S")
        
        # Salvando o snapshot da webcam
        if frame_atual is not None:
            if not os.path.exists(PASTA_CAPTURAS):
                os.makedirs(PASTA_CAPTURAS)
            
            usuario_limpo = usuario.replace(" ", "_")
            horario_limpo = agora.strftime("%H-%M-%S")
            nome_arquivo = f"{PASTA_CAPTURAS}/{usuario_limpo}_{acao_nome}_{horario_limpo}.jpg"
            
            cv2.imwrite(nome_arquivo, frame_atual)
            print(f"[LOG] Print da webcam salvo em: {nome_arquivo}")

        # Atualizando a lista do histórico
        novo_registro = {
            "usuario": usuario,
            "horario": horario_texto,
            "gesto": gesto_atual,
            "estado": "LIGADA" if maquina_ligada else "DESLIGADA"
        }
        historico_acoes.insert(0, novo_registro)

    return jsonify({
        "gesto": gesto_atual,
        "maquina_ligada": maquina_ligada,
        "historico": historico_acoes
    })

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)