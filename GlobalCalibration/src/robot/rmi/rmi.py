import socket
import threading
import time
import struct
import math
import errno
from .communication import RMICommunication
from .model import *
import json
from loguru import logger

NEED_MOVE = False

class RMIDriver:
    def __init__(self):
        self.timeout = 5
        self.state = 'VOID'
        self.mode = 'NONE'
        self.cmd_seq_id = 0
        self.snd_seq_id = 0
        self.rcv_seq_id = 0
        self.alive = True
        self.shutdown_flag = False
        self.check_seq_id_flag = False
        self.lock = threading.Lock()
        self.send_th_event = threading.Event()
        self.sending_thread = threading.Thread(target=self.sending_thread_function, daemon=False)
        self.sending_thread.start()
        self.parse_th_event = threading.Event()
        self.parsing_thread = threading.Thread(target=self.parsing_thread_function, daemon=False)
        self.parsing_thread.start()
        self.read_joint_angles_ok = False
        self.rmi_comm = RMICommunication()

    def init(self, ip, joint_number):
        self.connection = {'ip_address': ip, 'port_number': 16001}
        self.joint_number = joint_number
        self.instruction_list = []
        self.target_pos = [0.0] * joint_number
        self.current_pos = [0.0] * joint_number
        self.current_vel = [0.0] * joint_number
        self.current_eff = [0.0] * joint_number
        if self.init_socket(16001) == 0:
            self.send_request(self.rmi_comm.cmc_Connect())
            start_time = time.time()
            while self.state != 'CONNECTED':
                if time.time() - start_time < self.timeout:
                    if self.state != 'ERROR':
                        time.sleep(0.5)
                    else:
                        self.close_socket()
                        print("[RMI DRIVER]: An error occurred while attempting connection.")
                        raise Exception("Connection error")
                else:
                    self.close_socket()
                    print("[RMI DRIVER]: Remote controller did not accept connection before timeout.")
                    raise Exception("Connection timeout")
            self.close_socket()
            if self.init_socket(self.connection['port_number']) != 0:
                print(f"[RMI DRIVER]: Socket connection failed (controller port: {self.connection['port_number']}).")
                raise Exception("Socket connection failed")
        else:
            print("[RMI DRIVER]: Socket connection failed (default port).")
            raise Exception("Socket connection failed")
        self.send_request(self.rmi_comm.cmd_GetStatus())
        start_time = time.time()
        while self.state != 'READY':
            if time.time() - start_time < self.timeout:
                if self.state != 'ERROR':
                    if self.state == 'NOT_READY':
                        self.state = 'RESET'
                        self.send_request(self.rmi_comm.cmd_Reset())
                        print("[RMI DRIVER]: A reset request has been sent.")
                    else:
                        time.sleep(0.5)
                else:
                    print("[RMI DRIVER]: An error occurred while attempting to check remote controller status.")
                    raise Exception("Status check error")
            else:
                print("[RMI DRIVER]: Remote controller not ready in time.")
                raise Exception("Status check timeout")
        if NEED_MOVE:
            self.send_request(self.rmi_comm.cmd_Initialize())
            start_time = time.time()
            while self.state != 'INITIALIZED':
                if time.time() - start_time < self.timeout:
                    if self.state != 'ERROR':
                        time.sleep(0.5)
                    else:
                        print("[RMI DRIVER]: An error occurred while attempting initialization.")
                        raise Exception("Initialization error")
                else:
                    print("[RMI DRIVER]: Remote controller did not initialize before timeout.")
                    raise Exception("Initialization timeout")
        print(f"[RMI DRIVER]: Connection successfully established on {self.connection['ip_address']} port {self.connection['port_number']}!")
        self.send_request(self.rmi_comm.cmd_ReadJointAngles())
        while not self.read_joint_angles_ok:
            time.sleep(0.01)
        self.read_joint_angles_ok = False
        return True

    def get_state(self):
        return self.state

    def get_mode(self):
        return self.mode

    def close_connection(self):
        self.send_request(self.rmi_comm.cmd_Abort())
        start_time = time.time()
        while self.state != 'ABORT':
            if time.time() - start_time < self.timeout:
                if self.state != 'ERROR':
                    print("[RMI DRIVER]: Waiting for remote controller to abort...")
                    time.sleep(0.5)
                else:
                    self.alive = False
                    self.close_socket()
                    print("[RMI DRIVER]: An error occurred while attempting abort. Forcing...")
                    break
            else:
                self.alive = False
                self.close_socket()
                print("[RMI DRIVER]: Remote controller did not abort within timeout. Forcing...")
                break
        self.send_request(self.rmi_comm.cmc_Disconnect())
        print(f"[RMI DRIVER]: disconnect: {self.send_request('cmc_Disconnect')}")
        start_time = time.time()
        while self.state != 'DISCONNECTED':
            if time.time() - start_time < self.timeout:
                if self.state != 'ERROR':
                    print("[RMI DRIVER]: Waiting for remote controller to disconnect...")
                    time.sleep(0.5)
                else:
                    self.alive = False
                    self.close_socket()
                    print("[RMI DRIVER]: An error occurred while attempting disconnection. Forcing...")
                    break
            else:
                self.alive = False
                self.close_socket()
                print("[RMI DRIVER]: Remote controller did not disconnect within timeout. Forcing...")
                break
        print("[RMI DRIVER]: Clean disconnection successful!")
        self.alive = False
        self.socket.shutdown(socket.SHUT_RDWR)
        self.close_socket()

    def get_rmi_status(self):
        self.send_request(self.rmi_comm.cmd_GetStatus())

    def trigger_output_io(self, index, pulse_duration=0.03):

        self.send_request(self.rmi_comm.cmd_WriteDOUT(index, PortValue.OFF))
        time.sleep(0.005)
        self.send_request(self.rmi_comm.cmd_WriteDOUT(index, PortValue.ON))
        time.sleep(pulse_duration)
        self.send_request(self.rmi_comm.cmd_WriteDOUT(index, PortValue.OFF))

    def get_position(self):
        with self.lock:
            self.current_pos[0] = float(self.joint_position['joint_angle']['jnt_1']) * math.pi / 180
            self.current_pos[1] = float(self.joint_position['joint_angle']['jnt_2']) * math.pi / 180
            self.current_pos[2] = float(self.joint_position['joint_angle']['jnt_3']) * math.pi / 180
            # self.current_pos[2] = float((self.joint_position['joint_angle']['jnt_3'] + self.joint_position['joint_angle']['jnt_2'])) * math.pi / 180
            self.current_pos[3] = float(self.joint_position['joint_angle']['jnt_4']) * math.pi / 180
            self.current_pos[4] = float(self.joint_position['joint_angle']['jnt_5']) * math.pi / 180
            self.current_pos[5] = float(self.joint_position['joint_angle']['jnt_6']) * math.pi / 180
        return self.current_pos

    
    def get_joint_position(self):
        self.read_joint_angles_ok = False
        self.send_request(self.rmi_comm.cmd_ReadJointAngles())
        while not self.read_joint_angles_ok:
            time.sleep(0.01)
        return self.get_position()
    
    def get_cartesian_position(self):
        self.read_cartesian_pos_ok = False
        self.send_request(self.rmi_comm.cmd_ReadCartesianPosition())
        while not self.read_cartesian_pos_ok:
            time.sleep(0.01)
        return self.cart_positon


    def get_u_frame_tool(self, frame_num):
        self.read_u_frame_tool = False
        self.send_request(self.rmi_comm.cmd_ReadUFrameData(frame_num))
        while not self.read_u_frame_tool:
            time.sleep(0.01)
        return self.u_frame_position
    
    def get_u_tool_data(self, tool_num):
        self.read_u_tool = False
        self.send_request(self.rmi_comm.cmd_ReadUToolData(tool_num))
        while not self.read_u_tool:
            time.sleep(0.01)
        return self.u_tool_position

    
    def get_velocity(self):
        self.current_vel = [0.0] * 6
        return self.current_vel

    def get_effort(self):
        self.current_eff = [0.0] * 6
        return self.current_eff

    def set_mode(self, mode):
        self.mode = mode

    def set_state(self, state):
        self.state = state

    def set_target_position(self, pos_target):
        """设置关节点位，设置之后移动到此位置，异步执行接口

        Args:
            pos_target (_type_): _description_

        Raises:
            Exception: _description_
        """
        if len(pos_target) == self.joint_number:
            si = SpeedInfo(speed_type = SpeedType.PERC, speed_value= 2)
            ti = TermInfo(term_type = TermType.FINE, term_value=0)
            ja = JointAngle(
                jnt_1=float(pos_target[0]) * 180 / math.pi, 
                jnt_2=float(pos_target[1]) * 180 / math.pi, 
                jnt_3=float((pos_target[2] - pos_target[1])) * 180 / math.pi, jnt_4=float(pos_target[3]) * 180 / math.pi, 
                jnt_5=float(pos_target[4]) * 180 / math.pi, 
                jnt_6=float(pos_target[5]) * 180 / math.pi, 
                jnt_7=0, 
                jnt_8=0, 
                jnt_9=0
                )
            self.cmd_seq_id += 1
            cmd = self.rmi_comm.ins_JointMotionJRep(self.cmd_seq_id, MotionType.ABS, ja, si, ti)
            logger.info("send target pos {}", cmd)
            self.instruction_list.append(cmd)
        else:
            print("[RMI DRIVER]: Requested joint positions is different from set joint number.")
            raise Exception("Joint position mismatch")

    def set_target_pos_vel(self, pos_target, vel_target, fine_motion):
        if len(pos_target) == self.joint_number:
            si = {'SpeedType': 'TIME', 'value': vel_target}
            ti = {'TermType': 'FINE', 'value': 100} if fine_motion else {'TermType': 'CNT', 'value': 100}
            ja = {
                'jnt_1': float(pos_target[0]) * 180 / math.pi,
                'jnt_2': float(pos_target[1]) * 180 / math.pi,
                'jnt_3': float((pos_target[2] - pos_target[1])) * 180 / math.pi,
                'jnt_4': float(pos_target[3]) * 180 / math.pi,
                'jnt_5': float(pos_target[4]) * 180 / math.pi,
                'jnt_6': float(pos_target[5]) * 180 / math.pi,
                'jnt_7': 0.0,
                'jnt_8': 0.0,
                'jnt_9': 0.0
            }
            self.cmd_seq_id += 1
            self.instruction_list.append(f"ins_JointMotionJRep SequenceID={self.cmd_seq_id} MotionType=ABS {ja} {si} {ti}")
        else:
            print("[RMI DRIVER]: Requested joint positions is different from set joint number.")
            raise Exception("Joint position mismatch")

    def parsing_thread_function(self):
        time.sleep(1)
        while self.alive:
            self.parse_response()
            if self.state == 'ERROR' and not self.shutdown_flag:
                self.shutdown_flag = True
                print("[RMI DRIVER]: Error detected, requesting details...")
                self.send_request(self.rmi_comm.cmd_ReadError())
            time.sleep(0.01)

    def sending_thread_function(self):
        start_time = time.time()
        while self.alive:
            if self.state == 'INITIALIZED':
                # if time.time() - start_time > 0.035:
                #     start_time = time.time()
                #     self.send_request(self.rmi_comm.cmd_ReadJointAngles())
                #     time.sleep(0.1)
                if self.instruction_list:
                    try:
                        self.snd_seq_id = int(self.instruction_list[0].split('SequenceID":')[1].split(',')[0])
                    except ValueError:
                        print("[RMI DRIVER]: STOI error.")
                    # if self.snd_seq_id - self.rcv_seq_id < 8:
                    req = self.instruction_list.pop(0)
                    self.send_request(req)
                    logger.info(f"instruction_list.front(): {req}.")
                    time.sleep(0.005)

    def init_socket(self, port_number):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setblocking(True)
        # 绑定特定的客户端端口
        client_port = 8088
        # TODO enable
        #self.socket.bind(('0.0.0.0', client_port))
        self.socket_address = (self.connection['ip_address'], port_number)
        try:
            self.socket.connect(self.socket_address)
        except BlockingIOError as e:
            if e.errno != errno.EINPROGRESS:
                print(f"[RMI DRIVER]: {e} during 'connect()'.")
                return e.errno
            for _ in range(10):
                try:
                    self.socket.connect(self.socket_address)
                    break
                except BlockingIOError as e:
                    if e.errno != errno.EALREADY:
                        print(f"[RMI DRIVER]: {e} during 'connect()'.")
                        return e.errno
                time.sleep(0.5)
            else:
                return -1
        return 0

    def send_request(self, msg_out):
        print(f"[sendRequest]: request : {msg_out}")
        try:
            sent = self.socket.send(msg_out.encode())
            if sent > 0:
                print("[sendRequest]: SENT")
                return True
            else:
                print("[sendRequest]: NOT SENT")
                return False
        except Exception as e:
            print(f"[sendRequest]: {e}")
            return False

    def parse_response(self):
        try:
            msg, _ = self.socket.recvfrom(1000)
            msg = msg.decode().strip()
            if msg:
                print(f"[parseResponse]: msg in : {msg}")
                if "Communication" in msg:
                    return self.parse_communication(msg)
                elif "Command" in msg:
                    return self.parse_command(msg)
                elif "Instruction" in msg:
                    return self.parse_instruction(msg)
                else:
                    print("[RMI DRIVER]: Unknown packet type received.")
                    return False
            else:
                return False
        except:
            return False

    def parse_communication(self, msg_in):
        print(f"[parseCommunication]: response : {msg_in}")
        if "FRC_Connect" in msg_in:
            return self.parse_connect(msg_in)
        elif "FRC_Disconnect" in msg_in:
            return self.parse_disconnect(msg_in)
        elif "FRC_Terminate" in msg_in:
            return self.parse_terminate()
        elif "FRC_SystemFault" in msg_in:
            return self.parse_system_fault(msg_in)
        else:
            print("[RMI DRIVER]: Unknown communication packet received.")
            return False

    def parse_command(self, msg_in):
        print(f"[parseCommand]: response : {msg_in}")
        if "FRC_Initialize" in msg_in:
            return self.parse_initialize(msg_in)
        elif "FRC_Abort" in msg_in:
            return self.parse_abort(msg_in)
        elif "FRC_Pause" in msg_in:
            return self.parse_pause(msg_in)
        elif "FRC_Continue" in msg_in:
            return self.parse_continue(msg_in)
        elif "FRC_ReadError" in msg_in:
            return self.parse_read_error(msg_in)
        elif "FRC_SetUFrameUTool" in msg_in:
            return self.parse_set_uframe_utool(msg_in)
        elif "FRC_GetStatus" in msg_in:
            return self.parse_get_status(msg_in)
        elif "FRC_ReadUFrameData" in msg_in:
            return self.parse_read_uframe_data(msg_in)
        elif "FRC_WriteUFrameData" in msg_in:
            return self.parse_write_uframe_data(msg_in)
        elif "FRC_ReadUToolData" in msg_in:
            return self.parse_read_utool_data(msg_in)
        elif "FRC_WriteUToolData" in msg_in:
            return self.parse_write_utool_data(msg_in)
        elif "FRC_ReadDIN" in msg_in:
            return self.parse_read_din(msg_in)
        elif "FRC_WriteDOUT" in msg_in:
            return self.parse_write_dout(msg_in)
        elif "FRC_ReadCartesianPosition" in msg_in:
            return self.parse_read_cartesian_position(msg_in)
        elif "FRC_ReadJointAngles" in msg_in:
            return self.parse_read_joint_angles(msg_in)
        elif "FRC_SetOverRide" in msg_in:
            return self.parse_set_override(msg_in)
        elif "FRC_GetUFrameUTool" in msg_in:
            return self.parse_get_uframe_utool(msg_in)
        elif "FRC_ReadPositionRegister" in msg_in:
            return self.parse_read_position_register(msg_in)
        elif "FRC_WritePositionRegister" in msg_in:
            return self.parse_write_position_register(msg_in)
        elif "FRC_Reset" in msg_in:
            return self.parse_reset(msg_in)
        elif "FRC_ReadTCPSpeed" in msg_in:
            return self.parse_read_tcp_speed(msg_in)
        else:
            print("[RMI DRIVER]: Unknown command packet received.")
            return True

    def parse_instruction(self, msg_in):
        print(f"[parseInstruction]: {msg_in}.")
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        else:
            self.rcv_seq_id = int(msg_in.split("SequenceID=")[1].split()[0])
            self.instruction_parsed = True
        return True

    def parse_connect(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id == 0:
            self.state = 'CONNECTED'
            self.connection['port_number'] = msg_obj['PortNumber']
            self.connection['major_version'] = msg_obj["MajorVersion"]
            self.connection['minor_version'] = msg_obj["MinorVersion"]
        else:
            self.state = 'ERROR'
        return True

    def parse_disconnect(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id == 0:
            self.state = 'DISCONNECTED'
        else:
            self.state = 'ERROR'
        return True

    def parse_terminate(self):
        self.state = 'DISCONNECTED'
        print("[RMI DRIVER]: Received termination signal from remote controller.")
        return True

    def parse_system_fault(self, msg_in):
        msg_obj = json.loads(msg_in)
        fault_seq_id = msg_obj['SequenceID']
        print(f"[RMI DRIVER]: System fault occurred for sequence ID: {fault_seq_id}")
        self.state = 'ERROR'
        return True

    def parse_initialize(self, msg_in):
        print(f"[parseCommunication]: response : {msg_in}")
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id == 0:
            self.state = 'INITIALIZED'
        else:
            self.state = 'ERROR'
            print("---------------- Error occurred during initialization.")
        return True

    def parse_abort(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        self.state = 'ABORT'
        return True

    def parse_pause(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_continue(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_read_error(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        print(f"[RMI DRIVER]: Error data received: {msg_in}")
        return True

    def parse_set_uframe_utool(self, msg_in):
        msg_obj = json.loads(msg_in)
        logger.info("uframe_utool {}", msg_obj)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_get_status(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id == 0:
            self.state = 'READY'
        else:
            self.state = 'NOT_READY'
        return True

    def parse_read_uframe_data(self, msg_in):
        msg_obj = json.loads(msg_in)
        logger.info("read uframe {}", msg_obj)
        self.read_u_frame_tool = True
        
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_write_uframe_data(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_read_utool_data(self, msg_in):
        msg_obj = json.loads(msg_in)
        logger.info("read_utool_data {}", msg_obj)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
            return False
        self.u_tool_position = msg_obj['Frame']
        self.read_u_tool = True
        return True

    def parse_write_utool_data(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_read_din(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_write_dout(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_read_cartesian_position(self, msg_in):
        msg_obj = json.loads(msg_in)
        logger.info("CartesianPosition {}", msg_obj)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        self.read_cartesian_pos_ok = True
        self.cart_positon = msg_obj['Position']
        return True

    def parse_read_joint_angles(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id == 0:
            joint_angle = msg_obj['JointAngle']
            self.joint_position = {
                'joint_angle': {
                    'jnt_1': float(joint_angle['J1']),
                    'jnt_2': float(joint_angle['J2']),
                    'jnt_3': float(joint_angle['J3']),
                    'jnt_4': float(joint_angle['J4']),
                    'jnt_5': float(joint_angle['J5']),
                    'jnt_6': float(joint_angle['J6']),
                }
            }
            self.read_joint_angles_ok = True
        else:
            self.state = 'ERROR'
        return True

    def parse_set_override(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_get_uframe_utool(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_read_position_register(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_write_position_register(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def parse_reset(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id == 0:
            self.state = 'NOT_READY'
        else:
            self.state = 'ERROR'
        return True

    def parse_read_tcp_speed(self, msg_in):
        msg_obj = json.loads(msg_in)
        error_id = msg_obj['ErrorID']
        if error_id != 0:
            self.state = 'ERROR'
        return True

    def close_socket(self):
        if hasattr(self, 'socket'):
            self.socket.close()
    
    def close(self):
        self.alive = False
        self.parsing_thread.join(timeout=0.1)
        self.sending_thread.join(timeout=0.1)
        self.close_socket()
        
    