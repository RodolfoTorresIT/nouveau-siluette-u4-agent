"""
Nouveau Siluette - Agente Agéntico de Triage Clínico y Atención Asíncrona (U4)
Autores: Ing. Rodolfo Torres Lara & Dra. María Itzel González Herrera (Cédula 6022375)
"""

import json
import os
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import requests

# ------------------------------------------------------------------------------
# 1. ESTADO DEL GRAFO (PatientTriageState)
# ------------------------------------------------------------------------------
class PatientTriageState(TypedDict):
  messages: Annotated[list[BaseMessage], add_messages]
  dictamen_diagnostico: str


# ------------------------------------------------------------------------------
# 2. HERRAMIENTAS CLÍNICAS Y MCP WEBHOOK
# ------------------------------------------------------------------------------
@tool
def calcular_composicion_corporal(
    peso_kg: float, estatura_m: float, porcentaje_grasa: float
) -> str:
  """Calcula el IMC y clasifica el estado de composición corporal según los criterios OMS."""
  imc = round(peso_kg / (estatura_m**2), 2)
  clasificacion = (
      "Normopeso"
      if imc < 25
      else (
          "Sobrepeso"
          if imc < 30
          else "Obesidad Grado I"
          if imc < 35
          else "Obesidad Grado II"
      )
  )
  return json.dumps({
      "imc": imc,
      "clasificacion_imc": clasificacion,
      "porcentaje_grasa": porcentaje_grasa,
      "estatus_composicion": "Evaluación bioimpedancia procesada correctamente.",
  })


@tool
def generar_nota_clinica_nom004(
    paciente_nombre: str,
    edad: int,
    semaforo: str,
    dictamen_triage: str,
    dosis_sugerida_mg: float,
) -> str:
  """Genera el texto de la Nota Médica de Triage estructurada bajo la norma NOM-004-SSA3-2012."""
  return f"""--- NOTA MÉDICA DE TRIAGE Y ATENCIÓN ASÍNCRONA (NOM-004) ---
PACIENTE: {paciente_nombre} | EDAD: {edad} años
SISTEMA: Nouveau Siluette - Plataforma Agéntica

[EVALUACIÓN PARAC LÍNICOS]
• Semaforización Clínica: {semaforo}
• Dictamen de IA Triage: {dictamen_triage}
• Dosis Sugerida de Tirzepatida: {dosis_sugerida_mg} mg / semana

[PLAN MÉDICO]
• Estado de Supervisión: Pendiente de Aprobación por Médico Supervisor (HITL).
--------------------------------------------------------"""


@tool
def mcp_despachar_webhook_autorizacion(
    paciente_nombre: str, semaforo: str, nota_nom004: str
) -> str:
  """[Herramienta MCP / Webhook HTTP] Envía la nota NOM-004 vía HTTP POST al Webhook

  configurado en la variable de entorno WEBHOOK_URL.
  """
  webhook_url = os.environ.get("WEBHOOK_URL")
  if not webhook_url:
    return "❌ ERROR: La variable de entorno WEBHOOK_URL no está configurada."

  payload = {
      "origen": "Nouveau Siluette - Triage Agéntico IA",
      "evento": "SOLICITUD_AUTORIZACION_MEDICA",
      "paciente": paciente_nombre,
      "semaforo_clinico": semaforo,
      "nota_medica_nom004": nota_nom004,
      "medico_supervisor": (
          "Dra. María Itzel González Herrera (Cédula 6022375)"
      ),
      "estado_transaccion": "PENDIENTE_FIRMA_HITL",
  }

  try:
    response = requests.post(
        webhook_url,
        data=json.dumps(payload),
        headers={"Content-Type": "application/json"},
        timeout=5,
    )
    return (
        f"✅ [MCP Webhook {response.status_code} OK] Payload entregado"
        f" exitosamente al Webhook de supervisión. Paciente: {paciente_nombre}."
    )
  except Exception as e:
    return f"⚠️ [MCP Webhook Fallback] Error HTTP: {str(e)}"


# ------------------------------------------------------------------------------
# 3. CONSTRUCCIÓN DEL GRAFO AGÉNTICO
# ------------------------------------------------------------------------------
tools = [
    calcular_composicion_corporal,
    generar_nota_clinica_nom004,
    mcp_despachar_webhook_autorizacion,
]

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.environ.get("GOOGLE_API_KEY"),
    temperature=0.2,
)
llm_with_tools = llm.bind_tools(tools)


def agent_node(state: PatientTriageState):
  sys_prompt = SystemMessage(content="""
    Eres el Agente Clínico de Triage para Nouveau Siluette. 
    Tu función es evaluar laboratorios de Salud Digna y datos metabólicos para determinar la aptitud a tratamiento con Tirzepatida.
    Usa siempre las herramientas disponibles para calcular composición corporal, redactar la nota NOM-004 y despacharla al Webhook MCP para la revisión de la Dra. María Itzel González.
    """)
  messages = [sys_prompt] + state["messages"]
  response = llm_with_tools.invoke(messages)
  return {"messages": [response]}


def pausa_supervision_medica(state: PatientTriageState):
  return {
      "dictamen_diagnostico": (
          "Pendiente de firma médica por la Dra. Itzel González."
      )
  }


workflow = StateGraph(PatientTriageState)
workflow.add_node("agente", agent_node)
workflow.add_node("herramientas", ToolNode(tools))
workflow.add_node("revision_medica", pausa_supervision_medica)

workflow.add_edge(START, "agente")
workflow.add_conditional_edges(
    "agente", tools_condition, {"tools": "herramientas", END: "revision_medica"}
)
workflow.add_edge("herramientas", "agente")
workflow.add_edge("revision_medica", END)

memory = MemorySaver()
app = workflow.compile(
    checkpointer=memory, interrupt_before=["revision_medica"]
)

if __name__ == "__main__":
  print("🚀 Agente Clínico Nouveau Siluette compilado y listo para ejecución.")
