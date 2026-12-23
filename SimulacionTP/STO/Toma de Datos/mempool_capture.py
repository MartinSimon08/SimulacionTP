import asyncio
import websockets
import json
import csv
import logging
from datetime import datetime, timezone, timedelta
from typing import Dict, Any
import socket

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# URL del endpoint de WebSocket de Blockchain.com
WEBSOCKET_URL = "wss://ws.blockchain.info/inv"

def check_internet_connectivity() -> bool:
    """Verifica la conectividad a internet antes de intentar la conexión WebSocket."""
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=5)
        return True
    except OSError:
        return False

def test_blockchain_connectivity() -> bool:
    """Verifica si blockchain.info está accesible."""
    try:
        socket.create_connection(("ws.blockchain.info", 443), timeout=10)
        return True
    except OSError:
        return False

def calculate_transaction_fee(tx: Dict[str, Any]) -> tuple[int, int]:
    """
    Calcula el fee de una transacción y retorna (fee_sats, size_bytes).
    Retorna (0, 0) si no se puede calcular.
    """
    try:
        # Calcular total de inputs
        inputs = tx.get('inputs', [])
        total_input = 0
        for inp in inputs:
            prev_out = inp.get('prev_out', {})
            value = prev_out.get('value', 0)
            if isinstance(value, (int, float)) and value > 0:
                total_input += value
        
        # Calcular total de outputs
        outputs = tx.get('out', [])
        total_output = 0
        for out in outputs:
            value = out.get('value', 0)
            if isinstance(value, (int, float)) and value > 0:
                total_output += value
        
        # Calcular fee
        fee_sats = total_input - total_output
        size_bytes = tx.get('size', 0)
        
        # Validaciones básicas
        if fee_sats < 0:
            logger.warning("Fee calculado es negativo - transacción inválida")
            return 0, 0
        
        if size_bytes <= 0:
            logger.warning("Tamaño de transacción inválido")
            return 0, 0
        
        return fee_sats, size_bytes
        
    except Exception as e:
        logger.error(f"Error calculando fee: {e}")
        return 0, 0

async def process_transaction(data: Dict[Any, Any], writer: csv.DictWriter, counter: Dict[str, int]) -> bool:
    """
    Procesa una transacción individual y la escribe al CSV.
    Retorna True si la transacción fue procesada exitosamente.
    """
    try:
        # Generamos timestamp de alta precisión AL RECIBIR el mensaje
        capture_time = datetime.now(timezone.utc)
        
        # Verificar que es un mensaje de transacción válido
        if not (isinstance(data, dict) and data.get('op') == 'utx' and 'x' in data):
            logger.debug(f"Mensaje ignorado - no es una transacción: {data.get('op', 'unknown')}")
            return False
        
        tx = data['x']
        
        # Extraer datos básicos
        txid = tx.get('hash')
        if not txid:
            logger.warning("Transacción sin hash válido")
            return False
        
        # Calcular fee y tamaño
        fee_sats, size_bytes = calculate_transaction_fee(tx)
        
        if fee_sats <= 0 or size_bytes <= 0:
            logger.debug(f"TX {txid[:12]}... - Fee o tamaño inválido: fee={fee_sats}, size={size_bytes}")
            return False
        
        # Calcular fee rate
        fee_rate = fee_sats / size_bytes
        
        # Escribir al CSV
        writer.writerow({
            'timestamp_utc': capture_time.isoformat(),
            'txid': txid,
            'fee_sats': fee_sats,
            'size_bytes': size_bytes,
            'fee_rate_sats_per_byte': round(fee_rate, 4)
        })
        
        counter['processed'] += 1
        
        # Log cada 10 transacciones para no saturar la consola
        if counter['processed'] % 10 == 0:
            logger.info(f"✅ Procesadas {counter['processed']} transacciones | Última: {txid[:12]}... | Fee Rate: {fee_rate:.2f} sats/byte")
        
        return True
        
    except Exception as e:
        logger.error(f"Error procesando transacción: {e}")
        return False

async def listen_to_mempool_with_reconnect(max_retries: int = 5, duration_hours: float = None) -> None:
    """
    Se conecta al WebSocket con lógica de reconexión automática.
    
    Args:
        max_retries: Número máximo de reintentos de conexión
        duration_hours: Duración en horas (None = infinito)
    """
    # Verificar conectividad antes de empezar
    if not check_internet_connectivity():
        logger.error("❌ Sin conectividad a internet. Verifica tu conexión de red.")
        return
    
    if not test_blockchain_connectivity():
        logger.error("❌ No se puede conectar a blockchain.info. El servicio podría estar caído.")
        return
    
    logger.info("✅ Conectividad verificada correctamente.")
    
    # Calcular tiempo de finalización si se especifica duración
    start_time = datetime.now(timezone.utc)
    end_time = None
    if duration_hours:
        end_time = start_time + timedelta(hours=duration_hours)
        logger.info(f"⏱️  Captura programada por {duration_hours} horas")
        logger.info(f"🕐 Inicio: {start_time.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        logger.info(f"🕐 Fin programado: {end_time.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"mempool_data_final_{timestamp_str}.csv"
    
    logger.info("🚀 Iniciando captura de datos desde Blockchain.com")
    logger.info(f"📁 Guardando en: {filename}")
    if not duration_hours:
        logger.info("⏹️  Presiona CTRL-C para detener la captura")
    
    # Contador para estadísticas
    counter = {'processed': 0, 'errors': 0, 'reconnects': 0}
    
    try:
        with open(filename, mode='w', newline='', encoding='utf-8') as csv_file:
            fieldnames = ['timestamp_utc', 'txid', 'fee_sats', 'size_bytes', 'fee_rate_sats_per_byte']
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            csv_file.flush()  # Asegurar que el encabezado se escriba inmediatamente
            
            retry_count = 0
            
            while retry_count < max_retries:
                try:
                    logger.info(f"🔗 Conectando a WebSocket... (Intento {retry_count + 1}/{max_retries})")
                    
                    # Configurar timeout para la conexión
                    async with websockets.connect(
                        WEBSOCKET_URL,
                        ping_interval=20,  # Ping cada 20 segundos
                        ping_timeout=10,   # Timeout para ping
                        close_timeout=10,  # Timeout para close
                        max_size=10**6     # 1MB max message size
                    ) as websocket:
                        
                        logger.info("✅ Conexión WebSocket establecida")
                        
                        # Enviar mensaje de suscripción
                        subscribe_message = {"op": "unconfirmed_sub"}
                        await websocket.send(json.dumps(subscribe_message))
                        logger.info("📡 Suscripción enviada. Esperando transacciones...")
                        
                        # Reset retry counter on successful connection
                        retry_count = 0
                        
                        # Escuchar mensajes
                        async for message in websocket:
                            try:
                                # Verificar si se ha alcanzado el tiempo límite
                                if end_time and datetime.now(timezone.utc) >= end_time:
                                    logger.info("⏰ Tiempo de captura completado. Finalizando...")
                                    await websocket.close()
                                    return
                                
                                data = json.loads(message)
                                
                                # Procesar la transacción
                                success = await process_transaction(data, writer, counter)
                                if success:
                                    csv_file.flush()  # Escribir inmediatamente al archivo
                                else:
                                    counter['errors'] += 1
                                    
                            except json.JSONDecodeError:
                                logger.warning("⚠️  Mensaje con JSON inválido recibido")
                                counter['errors'] += 1
                            except Exception as e:
                                logger.error(f"❌ Error procesando mensaje: {e}")
                                counter['errors'] += 1
                                
                        # Si llegamos aquí, la conexión se cerró normalmente
                        logger.warning("⚠️  Conexión WebSocket cerrada por el servidor")
                        
                except websockets.exceptions.ConnectionClosed:
                    logger.warning("⚠️  Conexión WebSocket cerrada inesperadamente")
                    retry_count += 1
                    counter['reconnects'] += 1
                except websockets.exceptions.WebSocketException as e:
                    logger.error(f"❌ Error de WebSocket: {e}")
                    retry_count += 1
                    counter['reconnects'] += 1
                except Exception as e:
                    logger.error(f"❌ Error inesperado: {e}")
                    retry_count += 1
                    counter['reconnects'] += 1
                
                # Esperar antes de reintentar
                if retry_count < max_retries:
                    wait_time = min(2 ** retry_count, 30)  # Backoff exponencial, máximo 30 segundos
                    logger.info(f"⏳ Esperando {wait_time} segundos antes de reconectar...")
                    await asyncio.sleep(wait_time)
            
            logger.error(f"❌ Máximo número de reintentos alcanzado ({max_retries})")
            
    except KeyboardInterrupt:
        logger.info("\n🛑 Captura detenida por el usuario")
    except Exception as e:
        logger.error(f"❌ Error general: {e}")
    finally:
        # Mostrar estadísticas finales
        logger.info("📊 ESTADÍSTICAS FINALES:")
        logger.info(f"   • Transacciones procesadas: {counter['processed']}")
        logger.info(f"   • Errores encontrados: {counter['errors']}")
        logger.info(f"   • Reconexiones realizadas: {counter['reconnects']}")
        logger.info(f"   • Archivo guardado: {filename}")

async def main(duration_hours: float = None):
    """
    Función principal que inicia la captura de datos.
    
    Args:
        duration_hours: Duración de la captura en horas (None = infinito)
    """
    await listen_to_mempool_with_reconnect(duration_hours=duration_hours)

if __name__ == "__main__":
    import sys
    
    # Verificar si se pasó un argumento de duración
    duration = None
    if len(sys.argv) > 1:
        try:
            duration = float(sys.argv[1])
            print(f"⏱️  Duración configurada: {duration} horas")
        except ValueError:
            print("❌ Error: La duración debe ser un número (ej: 1.5 para 1 hora y 30 minutos)")
            sys.exit(1)
    
    asyncio.run(main(duration))