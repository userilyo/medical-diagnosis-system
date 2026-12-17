import json
import re
import requests
import os
import logging
from typing import Dict, Any, List, Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model IDs live here so a retired model is a one-line change.
DEEPSEEK_MODEL = "deepseek-flash"
GEMINI_MODEL = "gemini-3.8-flash"
# These three go through OpenRouter. The dictionary keys are the app's internal
# names, kept so the rest of the app still works.
OPENROUTER_MODELS = {
    "o1-preview": "openai/gpt-6.2-sol",
    "openbiollm": "mistralai/mistral-large-4-0",       # NOT the real OpenBioLLM
    "biomistral": "anthropic/claude-sonnet-5.5",       # NOT the real BioMistral
}

# What each internal name really calls. Show these in the UI and in reports.
MODEL_LABELS = {
    "deepseek-api": f"DeepSeek ({DEEPSEEK_MODEL})",
    "deepseek": f"DeepSeek ({DEEPSEEK_MODEL})",
    "gemini-api": f"Gemini ({GEMINI_MODEL})",
    "gemini": f"Gemini ({GEMINI_MODEL})",
    **OPENROUTER_MODELS,
}

REQUEST_TIMEOUT = 90   # seconds
MAX_TOKENS = 8192      # reasoning tokens can count towards this limit

SYSTEM_PROMPT = (
    "You are a medical diagnostic assistant that analyzes patient symptoms and "
    "provides potential diagnoses with ICD-10 codes. Respond only with JSON in this "
    'format: {"diagnoses": [{"icd_code": "CODE", "condition": "NAME", '
    '"confidence": FLOAT, "reasoning": "EXPLANATION"}]}'
)

# Define ICD-10 validation functions here to avoid circular imports
def is_valid_icd10(code: str) -> bool:
    """
    Check if a string follows ICD-10 code pattern.
    
    Args:
        code: The code to check
        
    Returns:
        True if the code follows ICD-10 pattern, False otherwise
    """
    # Also accepts ICD-10-CM codes that contain letters, e.g. S72.001A or C4A.0
    pattern = r'^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$'
    return bool(re.match(pattern, code))

def standardize_icd10(code: str) -> str:
    """
    Standardize ICD-10 code format.
    
    Args:
        code: The ICD-10 code to standardize
        
    Returns:
        Standardized ICD-10 code
    """
    # Remove whitespace
    code = code.strip().upper()
    
    # Check if it has the basic pattern of a letter followed by numbers
    if re.match(r'^[A-Z]\d[0-9A-Z]{1,5}$', code):
        # Insert a dot after the first three characters if not present
        if len(code) > 3 and '.' not in code:
            code = code[:3] + '.' + code[3:]
        return code
    
    return code

# NOTE: the next two functions return made-up values and are no longer called.
# They are kept only in case another file imports them; otherwise delete them.
def simulate_llm_response(text: str, model_name: str) -> Dict[str, Any]:
    """
    Simulate LLM responses for demonstration purposes.
    
    Args:
        text: The input text
        model_name: The name of the model to simulate
    
    Returns:
        A simulated response in the format of the LLM
    """
    # Use model name to simulate different responses
    if "gemini" in model_name.lower():
        return {
            "diagnoses": [
                {
                    "icd_code": "I10",
                    "condition": "Essential hypertension",
                    "confidence": 0.85,
                    "reasoning": "Elevated blood pressure readings (160/95) and occasional chest discomfort suggest hypertension."
                },
                {
                    "icd_code": "R51",
                    "condition": "Headache",
                    "confidence": 0.80,
                    "reasoning": "Persistent headache for 3 days is a primary symptom noted in the patient's history."
                }
            ]
        }
    elif "deepseek" in model_name.lower():
        return {
            "diagnoses": [
                {
                    "icd_code": "I10",
                    "condition": "Essential hypertension",
                    "confidence": 0.90,
                    "reasoning": "Blood pressure of 160/95 indicates stage 2 hypertension, which aligns with the chest discomfort."
                },
                {
                    "icd_code": "R42",
                    "condition": "Dizziness",
                    "confidence": 0.75,
                    "reasoning": "Patient reports dizziness, which can be a symptom of hypertension or a separate condition."
                }
            ]
        }
    elif "openbiollm" in model_name.lower():
        return {
            "diagnoses": [
                {
                    "icd_code": "K59.00",
                    "condition": "Constipation, unspecified",
                    "confidence": 0.82,
                    "reasoning": "OpenBioLLM analysis: Abdominal discomfort and irregular bowel movements indicate constipation."
                },
                {
                    "icd_code": "K30",
                    "condition": "Functional dyspepsia",
                    "confidence": 0.75,
                    "reasoning": "OpenBioLLM assessment: Symptoms align with functional dyspepsia."
                }
            ]
        }
    elif "biomistral" in model_name.lower():
        return {
            "diagnoses": [
                {
                    "icd_code": "J06.9",
                    "condition": "Acute upper respiratory infection, unspecified",
                    "confidence": 0.85,
                    "reasoning": "BioMistral analysis: Upper respiratory symptoms indicate acute URI."
                },
                {
                    "icd_code": "R50.9",
                    "condition": "Fever, unspecified",
                    "confidence": 0.78,
                    "reasoning": "BioMistral assessment: Elevated temperature suggests febrile illness."
                }
            ]
        }
    elif "o1-preview" in model_name.lower() or "openai" in model_name.lower():
        return {
            "diagnoses": [
                {
                    "icd_code": "M79.1",
                    "condition": "Myalgia",
                    "confidence": 0.88,
                    "reasoning": "O1 Preview analysis: Muscle pain patterns suggest myalgia with high confidence."
                },
                {
                    "icd_code": "G93.3",
                    "condition": "Postviral fatigue syndrome",
                    "confidence": 0.70,
                    "reasoning": "O1 Preview assessment: Persistent fatigue following viral illness."
                }
            ]
        }
    else:  # fallback for any other model
        return {
            "diagnoses": [
                {
                    "icd_code": "I10",
                    "condition": "Essential hypertension",
                    "confidence": 0.88,
                    "reasoning": "Consistent with elevated blood pressure and associated symptoms."
                },
                {
                    "icd_code": "R51",
                    "condition": "Headache",
                    "confidence": 0.70,
                    "reasoning": "Persistent headache could be a primary condition or secondary to hypertension."
                }
            ]
        }

def extract_diagnoses_from_text(text: str) -> Dict[str, Any]:
    """
    Parse text response and extract medical information.
    
    Args:
        text: The text response to parse
    
    Returns:
        Parsed medical information
    """
    # Basic text parsing to extract medical information
    # This is a fallback when JSON parsing fails
    
    # Look for ICD codes in the text
    icd_pattern = r'[A-Z]\d{2}(?:\.\d{1,2})?'
    icd_codes = re.findall(icd_pattern, text)
    
    diagnoses = []
    
    if icd_codes:
        for code in icd_codes[:3]:  # Limit to first 3 codes
            diagnoses.append({
                "icd_code": code,
                "condition": f"Condition related to {code}",
                "confidence": 0.75,
                "reasoning": f"Extracted from text analysis: {code} mentioned in response."
            })
    else:
        # Fallback diagnosis if no ICD codes found
        diagnoses.append({
            "icd_code": "R69",
            "condition": "Illness, unspecified",
            "confidence": 0.60,
            "reasoning": "Unable to extract specific diagnostic codes from the response."
        })
    
    return {"diagnoses": diagnoses}

def create_prompt(symptoms: str, model_name: str) -> str:
    """
    Create a model-specific prompt for symptom analysis.
    
    Args:
        symptoms: The patient's symptoms text
        model_name: Name of the LLM model
    
    Returns:
        A formatted prompt for the LLM
    """
    # Base prompt for all models
    base_prompt = f"""
You are a medical diagnostic assistant. Analyze the following patient symptoms and provide potential diagnoses with ICD-10 codes.

Patient symptoms:
{symptoms}

Format your response as a JSON object with the following structure:
{{
  "diagnoses": [
    {{
      "icd_code": "LETTER##.#",
      "condition": "Condition name",
      "confidence": 0.XX,
      "reasoning": "Brief explanation of why this diagnosis is likely based on the symptoms"
    }}
  ]
}}

The confidence value should be between 0 and 1, where 1 indicates the highest confidence.
Add more entries to the list as needed, with the most probable diagnoses first.
Respond only with the JSON object.
"""
    return base_prompt

def get_api_key(name: str) -> Optional[str]:
    """Read an API key, ignoring accidental spaces or newlines around it."""
    return os.environ.get(name, "").strip() or None

def error_result(message: str) -> Dict[str, Any]:
    """A failed call: an error and no diagnoses, never a placeholder diagnosis."""
    return {"error": message, "diagnoses": []}

def parse_diagnoses(content: Optional[str], source: str) -> Dict[str, Any]:
    """Find the diagnoses JSON in a reply, including inside code fences or prose."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", content or ""):
        try:
            parsed, _ = decoder.raw_decode(content, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("diagnoses"), list):
            return parsed
    logger.error(f"{source} returned no usable diagnoses JSON")
    return error_result(f"{source} returned no usable diagnoses JSON")

def post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
    """POST JSON and include the provider's explanation in any HTTP error."""
    response = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
    return response.json()

def call_deepseek_api(prompt: str) -> Dict[str, Any]:
    """Call the DeepSeek API and return the parsed diagnoses."""
    api_key = get_api_key("DEEPSEEK_API_KEY")
    if not api_key:
        logger.error("DeepSeek API key not found in environment variables")
        return error_result("DeepSeek API key not available")

    logger.info(f"Calling DeepSeek API ({DEEPSEEK_MODEL})...")
    try:
        data = post_json(
            "https://api.deepseek.com/chat/completions",
            {"Authorization": f"Bearer {api_key}"},
            {
                "model": DEEPSEEK_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": MAX_TOKENS,
            },
        )
        return parse_diagnoses(data["choices"][0]["message"]["content"], "DeepSeek")
    except Exception as e:
        logger.error(f"Error calling DeepSeek API: {e}")
        return error_result(str(e))

def call_gemini_api(prompt: str) -> Dict[str, Any]:
    """Call the Google Gemini API and return the parsed diagnoses."""
    api_key = get_api_key("GEMINI_API_KEY")
    if not api_key:
        logger.error("Gemini API key not found in environment variables")
        return error_result("Gemini API key not available")

    logger.info(f"Calling Gemini API ({GEMINI_MODEL})...")
    try:
        data = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
            # Sent as a header, not in the URL, so the key cannot leak into logs
            {"x-goog-api-key": api_key},
            {
                "contents": [{"role": "user", "parts": [{"text": SYSTEM_PROMPT}, {"text": prompt}]}],
                "generationConfig": {
                    "temperature": 0.2,
                    "maxOutputTokens": MAX_TOKENS,
                    "responseMimeType": "application/json",
                },
            },
        )
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return parse_diagnoses(text, "Gemini")
    except Exception as e:
        logger.error(f"Error calling Gemini API: {e}")
        return error_result(str(e))

def call_openrouter_api(prompt: str, model_name: str) -> Dict[str, Any]:
    """Call one of OPENROUTER_MODELS and return the parsed diagnoses."""
    model_id = OPENROUTER_MODELS[model_name]
    api_key = get_api_key("OPENROUTER_API_KEY")
    if not api_key:
        logger.error("OpenRouter API key not found in environment variables")
        return error_result("OpenRouter API key not available")

    logger.info(f"Calling {model_id} via OpenRouter...")
    try:
        data = post_json(
            "https://openrouter.ai/api/v1/chat/completions",
            {"Authorization": f"Bearer {api_key}"},
            {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": MAX_TOKENS,
            },
        )
        if data.get("error"):
            raise RuntimeError(str(data["error"])[:300])
        return parse_diagnoses(data["choices"][0]["message"]["content"], model_id)
    except Exception as e:
        logger.error(f"Error calling {model_id} via OpenRouter: {e}")
        return error_result(str(e))

def call_openai_o1_api(prompt: str) -> Dict[str, Any]:
    """Call the OpenAI model that replaced o1-preview."""
    return call_openrouter_api(prompt, "o1-preview")

def call_openbiollm_api(prompt: str) -> Dict[str, Any]:
    """Call Mistral Large. This is not the real OpenBioLLM."""
    return call_openrouter_api(prompt, "openbiollm")

def call_biomistral_api(prompt: str) -> Dict[str, Any]:
    """Call Claude Sonnet. This is not the real BioMistral."""
    return call_openrouter_api(prompt, "biomistral")

def call_ollama_api(model_name: str, prompt: str) -> Dict[str, Any]:
    """
    Call the appropriate API based on model name to get a response.
    
    Args:
        model_name: The model to use (API-based service)
        prompt: The prompt to send to the model
    
    Returns:
        The parsed JSON response
    """
    # For DeepSeek API
    if model_name == "deepseek-api" or model_name == "deepseek":
        return call_deepseek_api(prompt)
        
    # For Gemini API
    if model_name == "gemini-api" or model_name == "gemini":
        return call_gemini_api(prompt)
    
    # For OpenAI O1 Preview API
    if model_name == "o1-preview" or model_name == "openai-o1":
        return call_openai_o1_api(prompt)
    
    # For OpenBioLLM API
    if model_name == "openbiollm" or model_name == "openbiollm-api":
        return call_openbiollm_api(prompt)
    
    # For BioMistral API
    if model_name == "biomistral" or model_name == "biomistral-api":
        return call_biomistral_api(prompt)
    
    logger.error(f"No API configured for model {model_name}")
    return error_result(f"No API configured for model {model_name}")

def check_openai_api_key() -> bool:
    """
    Check if OpenAI API key is available.
    
    Returns:
        True if OpenAI API key is available, False otherwise
    """
    import os
    return bool(os.getenv("OPENAI_API_KEY"))

def check_deepseek_api_key() -> bool:
    """
    Check if DeepSeek API key is available.
    
    Returns:
        True if DeepSeek API key is available, False otherwise
    """
    return bool(os.environ.get("DEEPSEEK_API_KEY"))

def check_gemini_api_key() -> bool:
    """
    Check if Gemini API key is available.
    
    Returns:
        True if Gemini API key is available, False otherwise
    """
    return bool(os.environ.get("GEMINI_API_KEY"))

def get_available_models() -> List[str]:
    """Get the models whose API key is set. May be empty."""
    available_models = []
    if get_api_key("DEEPSEEK_API_KEY"):
        available_models.append("deepseek-api")
    if get_api_key("GEMINI_API_KEY"):
        available_models.append("gemini-api")
    if get_api_key("OPENROUTER_API_KEY"):
        available_models.extend(OPENROUTER_MODELS)
    return available_models

def predict_with_llms(symptoms: str) -> Dict[str, Any]:
    """
    Generate predictions using the 5 configured LLMs (see MODEL_LABELS).
    
    Args:
        symptoms: The patient's symptoms text
    
    Returns:
        Dictionary containing predictions from each LLM with separate results per model
    """
    # Get the 5 target models
    models = get_available_models()
    
    # Try all 5 models; one without an API key is reported as an error
    target_models = ["deepseek-api", "gemini-api", "o1-preview", "openbiollm", "biomistral"]
    
    final_models = []
    for model in target_models:
        if model in models:
            final_models.append(model)
        else:
            final_models.append(model.replace("-api", ""))
    
    results = {
        "models": final_models, 
        "predictions": [],
        "individual_results": {},  # Separate results for each LLM
        "model_status": {},  # Track success/failure of each model
        "model_labels": {m: MODEL_LABELS[m] for m in final_models},  # What was really called
        "all_failed": False
    }
    
    logger.info(f"Using 5 LLM models for predictions: {final_models}")
    
    for model_name in final_models:
        try:
            prompt = create_prompt(symptoms, model_name)
            response = call_ollama_api(model_name, prompt)
            validated_response = validate_response(response)
            
            # Store individual model results with better error handling
            has_diagnoses = "diagnoses" in validated_response and len(validated_response["diagnoses"]) > 0
            has_error = validated_response.get("error") is not None
            
            # Successful only if the model really returned a diagnosis
            if has_diagnoses:
                status = "success"
            elif has_error:
                status = "error"
            else:
                status = "failed"
            
            results["individual_results"][model_name] = {
                "status": status,
                "response": validated_response,
                "error": validated_response.get("error", None)
            }
            
            results["model_status"][model_name] = status
            
            # Add model predictions to combined results
            if "diagnoses" in validated_response:
                for diagnosis in validated_response["diagnoses"]:
                    results["predictions"].append({
                        "model": model_name,
                        "icd_code": diagnosis.get("icd_code", ""),
                        "condition": diagnosis.get("condition", ""),
                        "confidence": diagnosis.get("confidence", 0.0),
                        "reasoning": diagnosis.get("reasoning", "")
                    })
        except Exception as e:
            logger.error(f"Error with model {model_name}: {str(e)}")
            results["individual_results"][model_name] = {
                "status": "error",
                "response": {},
                "error": str(e)
            }
            results["model_status"][model_name] = "error"
    
    # If every model failed, say so. Never invent a diagnosis.
    if not results["predictions"]:
        results["all_failed"] = True
        results["_system_note"] = "No LLM returned a diagnosis. See individual_results for the errors."
        logger.error(results["_system_note"])
    
    # Keep track of which models contributed to the predictions
    model_contributions = {}
    for pred in results["predictions"]:
        model = pred["model"]
        if model not in model_contributions:
            model_contributions[model] = 0
        model_contributions[model] += 1
    
    # Add a summary of model contributions
    results["model_contributions"] = [
        {"model": model, "prediction_count": count}
        for model, count in model_contributions.items()
    ]
    
    return results

def validate_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and clean up the response from the LLM.
    
    Args:
        response: Raw response from the LLM
    
    Returns:
        Cleaned and validated response
    """
    try:
        # Keep the original error so a failed call is reported as failed
        if response.get("error"):
            return error_result(response["error"])
        
        # Validate the response has the expected structure
        if "diagnoses" not in response:
            return {"error": "Missing diagnoses in response", "diagnoses": []}
        
        # Validate each diagnosis has required fields
        valid_diagnoses = []
        for diagnosis in response.get("diagnoses", []):
            # Ensure the diagnosis has an ICD code and condition name
            if not isinstance(diagnosis, dict) or not diagnosis.get("icd_code") or not diagnosis.get("condition"):
                continue
                
            # Standardize the code and skip anything that is not ICD-10 shaped
            icd_code = standardize_icd10(str(diagnosis["icd_code"]))
            if not is_valid_icd10(icd_code):
                logger.warning("Skipping a diagnosis with an invalid ICD-10 code")
                continue
            diagnosis["icd_code"] = icd_code
            
            # Confidence between 0 and 1; a missing value counts as 0, not a made-up score
            try:
                confidence = float(str(diagnosis.get("confidence")).strip().rstrip("%"))
            except ValueError:
                confidence = 0.0
            if confidence > 1.0:
                confidence /= 100.0  # Convert percentage to decimal
            diagnosis["confidence"] = confidence if 0.0 <= confidence <= 1.0 else 0.0
                
            valid_diagnoses.append(diagnosis)
        
        if not valid_diagnoses:
            return error_result("The model returned no valid diagnoses")
            
        return {"diagnoses": valid_diagnoses}
    except Exception as e:
        return {"error": str(e), "diagnoses": []}

def get_consolidated_icd_codes(llm_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract and consolidate ICD codes from all LLM results.
    
    Args:
        llm_results: Dictionary containing predictions from each LLM
    
    Returns:
        List of consolidated ICD codes with their sources
    """
    # Extract predictions
    predictions = llm_results.get("predictions", [])
    
    # Group predictions by ICD code
    code_groups = {}
    for pred in predictions:
        icd_code = pred.get("icd_code", "")
        if not icd_code or not is_valid_icd10(icd_code):
            continue
            
        if icd_code not in code_groups:
            code_groups[icd_code] = {
                "icd_code": icd_code,
                "condition": pred.get("condition", ""),
                "confidence": pred.get("confidence", 0.0),
                "models": [],
                "reasoning": []
            }
            
        # Add model and reasoning to the group
        code_groups[icd_code]["models"].append(pred.get("model", "unknown"))
        if pred.get("reasoning"):
            code_groups[icd_code]["reasoning"].append(pred.get("reasoning"))
            
        # Update confidence to the maximum confidence for this code
        code_groups[icd_code]["confidence"] = max(
            code_groups[icd_code]["confidence"],
            pred.get("confidence", 0.0)
        )
    
    # Convert groups to list and sort by confidence
    consolidated = list(code_groups.values())
    consolidated.sort(key=lambda x: x["confidence"], reverse=True)
    
    # Format reasoning as combined text
    for item in consolidated:
        item["reasoning"] = "; ".join(item["reasoning"])
        item["models"] = list(set(item["models"]))  # Remove duplicates
    
    return consolidated