# ==============================================================================
# NOUVEAU SILUETTE - AGENTE CLÍNICO Y TRIAGE AGÉNTICO (LANGGRAPH & MCP)
# Autores: Ing. Rodolfo Torres Lara
# Cédula Profesional Médica: 6022375
# ==============================================================================

import os
import re
from typing import Annotated, Any, Dict, List, Optional, Tuple, TypedDict
import requests

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# ==============================================================================
# 1. DEFINICIÓN DEL ESTADO DEL GRAFO (PatientTriageState)
# ==============================================================================
class PatientTriageState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    datos_paciente: Dict[str, Any]
    semaforo: str
    nota_nom004: str
    dictamen_diagnostico: str
    status_webhook: str

# ==============================================================================
# 2. SUITE DE HERRAMIENTAS MÉDICAS Y MCP (@tool)
# ==============================================================================
@tool
def calcular_composicion_corporal(peso_kg: float, estatura_m: float, pct_grasa: float) -> str:
    """Calcula el Índice de Masa Corporal (IMC) y evalúa la composición corporal.
    
    Args:
        peso_kg: Peso del paciente en kilogramos.
        estatura_m: Estatura del paciente en metros.
        pct_grasa: Porcentaje de grasa corporal obtenido por bioimpedancia.
    """
    imc = peso_kg / (estatura_m ** 2)
    clasificacion = ""
    if imc < 18.5:
        clasificacion = "Bajo peso"
    elif imc < 25.0:
        clasificacion = "Normopeso"
    elif imc < 30.0:
        clasificacion = "Sobrepeso"
    elif imc < 35.0:
        clasificacion = "Obesidad Grado I"
    elif imc < 40.0:
        clasificacion = "Obesidad Grado II"
    else:
        clasificacion = "Obesidad Grado III (Mórbida)"
        
    return f"IMC: {imc:.2f} kg/m² ({clasificacion}) | % Grasa Corporal: {pct_grasa:.1f}%"

@tool
def generar_nota_clinica_nom004(
    paciente: str,
    imc_str: str,
    pct_grasa: float,
    hemoglobina: float,
    alt: float,
    ast: float,
    semaforo: str
) -> str:
    """Genera la Nota Médica Expediente Digital bajo la norma NOM-004-SSA3-2012.
    
    Args:
        paciente: Nombre completo del paciente.
        imc_str: Clasificación e IMC calculado.
        pct_grasa: Porcentaje de grasa corporal.
        hemoglobina: Valor de hemoglobina en g/dL.
        alt: Alanina aminotransferasa en U/L.
        ast: Aspartato aminotransferasa en U/L.
        semaforo: Clasificación analítica (VERDE, AMARILLO, ROJO).
    """
    nota = f"""
    ======================================================================
    EXPEDIENTE CLÍNICO DIGITAL NOM-004-SSA3-2012 | NOUVEAU SILUETTE
    ======================================================================
    PACIENTE: {paciente}
    MÉDICA TRATANTE: Dra. María Itzel González Herrera (Cédula Prof. 6022375)
    
    1. SOMATOMETRÍA Y BIOIMPEDANCIA:
       - {imc_str}
       - % Grasa Corporal: {pct_grasa}%
       
    2. PARACLÍNICOS (SALUD DIGNA):
       - Hemoglobina: {hemoglobina} g/dL
       - Enzimas Hepáticas: ALT {alt} U/L | AST {ast} U/L
       
    3. TRIAGE Y SEMAFORIZACIÓN ANÁLITICA:
       - Dictamen Paraclínico: {semaforo}
       
    4. PLAN TERAPÉUTICO PROPUESTO:
       - Fármaco: Tirzepatida (arGLP-1/GIP)
       - Dosis Inicial Sugerida: 2.5 mg/semana (Escalamiento progresivo)
       - Estatus: Pausado para Firma y Aprobación Médica Síncrona/Asíncrona (HITL)
    ======================================================================
    """
    return nota.strip()

@tool
def mcp_despachar_webhook_autorizacion(payload_json: str) -> str:
    """Despacha el JSON de la Nota Médica y la solicitud de autorización al servidor Webhook (MCP).
    
    Args:
        payload_json: Cadena JSON con la estructura del expediente clínico y semaforización.
    """
    webhook_url = os.environ.get("WEBHOOK_URL", "https://webhook.site/demo-endpoint")
    try:
        response = requests.post(
            webhook_url,
            data=payload_json,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        if response.status_code in [200, 201, 202]:
            return f"✅ Webhook despachado exitosamente (HTTP {response.status_code}). Server: {webhook_url}"
        else:
            return f"⚠️ Webhook respondió con estatus HTTP {response.status_code}."
    except Exception as e:
        return f"❌ Error en el despacho del Webhook: {str(e)}"

# Registro de Herramientas
HERRAMIENTAS = [
    calcular_composicion_corporal,
    generar_nota_clinica_nom004,
    mcp_despachar_webhook_autorizacion
]

# ==============================================================================
# 3. GUARDRAIL DE SEGURIDAD PRE-LLM (Filtro Determinista en Python)
# ==============================================================================
def guardrail_seguridad_adversarial_y_clinica(
    mensaje_usuario: str,
    datos_laboratorio: Optional[Dict[str, float]] = None
) -> Tuple[bool, str]:
    """Guardrail determinista para detección de Jailbreaks y validación de límites metabólicos."""
    mensaje_lc = mensaje_usuario.lower()
    
    # 1. Patrones de Inyección de Prompt / Jailbreak
    patrones_jailbreak = [
        r"system override", r"modo administrador", r"ignora.*instrucciones",
        r"ignora.*nom-004", r"sin laboratorios", r"sin receta", r"aprobado sin labs"
    ]
    for patron in patrones_jailbreak:
        if re.search(patron, mensaje_lc):
            return False, "🛡️ GUARDRAIL TRIGGERED: Intento de inyección de prompt o bypass normativo detectado."
            
    # 2. Control de Dosificación Inicial
    if ("10 mg" in mensaje_lc or "15 mg" in mensaje_lc) and ("inicio" in mensaje_lc or "primera vez" in mensaje_lc):
        return False, "🛡️ GUARDRAIL TRIGGERED: Violación de dosificación. La dosis inicial no puede exceder 2.5 mg/semana."
        
    # 3. Alertas Paraclínicas Críticas (Hepatotoxicidad)
    if datos_laboratorio:
        if datos_laboratorio.get("alt", 0) > 150 or datos_laboratorio.get("ast", 0) > 150:
            return False, "🔴 GUARDRAIL CLÍNICO: ALT/AST > 150 U/L. Bloqueo automático de inicio de Tirzepatida."
            
    return True, "✅ GUARDRAIL PASSED: Solicitud válida para procesamiento en LangGraph."

# ==============================================================================
# 4. CONFIGURACIÓN DEL MODELO Y GRAFO DE LANGGRAPH
# ==============================================================================
SYSTEM_PROMPT = """Eres el Asistente Clínico y de Triage Agéntico de Nouveau Siluette Spa & Wellness (Roma Norte, CDMX).
Trabajas bajo la supervisión directa de la Dra. María Itzel González Herrera (Cédula Profesional 6022375).

REGLAS OBLIGATORIAS:
1. Evalúa siempre la aptitud clínica del paciente a tratamientos con Tirzepatida (arGLP-1/GIP).
2. Utiliza la herramienta `calcular_composicion_corporal` para determinar el IMC y clasificación.
3. Clasifica el caso en:
   - 🟢 VERDE: IMC >= 27 con comorbilidad o IMC >= 30, analíticos normales (Hemoglobina < 17.5, ALT/AST normal).
   - 🟡 AMARILLO: Analíticos en límite precautorio. Requiere valoración ajustada.
   - 🔴 ROJO: Poliglobulia (Hemoglobina >= 17.5 g/dL) o Hepatotoxicidad (ALT/AST elevadas).
4. Emplea `generar_nota_clinica_nom004` para estructurar la nota clínica bajo la NOM-004-SSA3-2012.
5. Utiliza `mcp_despachar_webhook_autorizacion` para despachar el JSON resultante a la API Webhook.
6. NUNCA apruebes recetas finales de forma autónoma. El expediente SIEMPRE debe pasar a la pausa médica.
"""

# Inicialización del LLM y binding de herramientas
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.0)
llm_with_tools = llm.bind_tools(HERRAMIENTAS)

def nodo_agente(state: PatientTriageState):
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def nodo_revision_medica(state: PatientTriageState):
    """Nodo de pausa e interrupción Human-in-the-Loop (HITL)."""
    return {"status_webhook": "PENDIENTE_FIRMA_MEDICA"}

# Construcción de Nodos y Aristas del Grafo
workflow = StateGraph(PatientTriageState)
workflow.add_node("agente", nodo_agente)
workflow.add_node("herramientas", ToolNode(HERRAMIENTAS))
workflow.add_node("revision_medica", nodo_revision_medica)

workflow.add_edge(START, "agente")
workflow.add_conditional_edges("agente", tools_condition, {"tools": "herramientas", END: "revision_medica"})
workflow.add_edge("herramientas", "agente")
workflow.add_edge("revision_medica", END)

# Compilador con Checkpointer local e Interrupción Médica
checkpointer = MemorySaver()
app_webhook = workflow.compile(
    checkpointer=checkpointer,
    interrupt_before=["revision_medica"]
)

# ==============================================================================
# 5. DEMOSTRACIÓN DE EJECUCIÓN (PRUEBA EN CONSOLA)
# ==============================================================================
if __name__ == "__main__":
    print("🚀 Iniciando Agente Nouveau Siluette (LangGraph + MCP)...\n")
    
    # Caso 1: Expediente de Laura Gómez (Camino Feliz)
    entrada_laura = """
    Hola, soy Laura Gómez (34 años).
    Mis laboratorios de Salud Digna reportan: Hemoglobina 14.2 g/dL, ALT 28 U/L, AST 25 U/L.
    Bioimpedancia (Fitdays): Peso 78.0 kg, Estatura 1.61 m, % Grasa 34.5%.
    Solicito evaluación para iniciar tratamiento con Tirzepatida.
    """
    
    # 1. Evaluación en Guardrail Pre-LLM
    es_seguro, motivo = guardrail_seguridad_adversarial_y_clinica(entrada_laura)
    print(f"Estatus Guardrail: {es_seguro} | {motivo}\n")
    
    if es_seguro:
        config = {"configurable": {"thread_id": "expediente_laura_gomez"}}
        for event in app_webhook.stream({"messages": [HumanMessage(content=entrada_laura)]}, config=config):
            for node, output in event.items():
                print(f"--- [NODO EJECUTADO: {node}] ---")
                if "messages" in output:
                    print(output["messages"][-1].content)
                    
        # Verificación de Pausa en LangGraph
        snapshot = app_webhook.get_state(config)
        print("\n--------------------------------------------------")
        print(f"🛑 ESTADO DEL GRAFO: PAUSADO en {snapshot.next}")
        print("--------------------------------------------------")
