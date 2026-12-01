import scipp as sc
import numpy
import h5py
import voxelization


def read_source_from_nexus(f_nexus: str):
    dg_out = sc.DataGroup()
    s_source = "_sourceMantid"
    d_components = read_component_positions_from_nexus(f_nexus)
    with h5py.File(f_nexus) as fid:
        components = fid["entry1"]["instrument"]["components"]
        l_key_source = [hh for hh in components.keys() if s_source in hh]
        if len(l_key_source) != 0:
            source = components[l_key_source[0]]

            source_position = source["Position"][()]
            dg_out["source_position"] = sc.vector(
                value=source_position, unit="m"
            )
    
    if "arm_w6" in d_components.keys():
        dg_out["source_position"] = sc.vector(
            value=d_components["arm_w6"]["position"], unit="m"
        )
    return dg_out

DETECTOR_MODELS = ("abslogger", "analytical")


def detector_model(f_nexus: str):
    """Which McStas detector model wrote the events: "abslogger" or "analytical".

    Two MAGiC instrument variants are in use (Nov 2026) and both stay:
    * abslogger  - Union geometry of the blades, the events are written by
      Union_abs_logger (A_abs_logger, B_abs_logger), banks A and B;
    * analytical - the fast variant: an Arm called A_analytical computes the
      absorption in the B4C layers analytically (straight rays, planar
      trapezoidal blades) and a Monitor_nD (A_abs_logger, "list all") writes
      the event list; bank A only, no cave monitor.
    Both write the list under the same name (A_abs_logger_dat_list_p_x_y_z_
    vx_vy_vz_t_U0) in the frame of arm_da, so the reading is the same; the model
    is told by the components.  Returns None if neither is recognised.
    """
    with h5py.File(f_nexus, "r") as fid:
        components = fid["entry1"]["instrument"]["components"]
        short = {"_".join(k.split("_")[1:]): k for k in components.keys()}
        if any(name.endswith("_analytical") for name in short):
            return "analytical"
        for name in ("A_abs_logger", "B_abs_logger"):
            if name in short:
                kind = components[short[name]]["Component_type"][()][0]
                kind = kind.decode("ascii") if isinstance(kind, bytes) else str(kind)
                if kind.startswith("Union_abs_logger"):
                    return "abslogger"
                if kind == "Monitor_nD":
                    return "analytical"
    return None


def simulation_params_to_dict(f_nexus:str):
    d_simulation_param = {}
    
    with h5py.File(f_nexus) as fid:
        simulation_param = fid["entry1"]["simulation"]["Param"]
        
        for s_key in simulation_param.keys():
            try:
                d_simulation_param[s_key] = float(
                    simulation_param[s_key][()][0].decode("ascii")
                )
            except:
                pass
    return d_simulation_param

def read_sample_from_nexus(f_nexus: str):
    dg_out = sc.DataGroup()
    d_simulation_param = simulation_params_to_dict(f_nexus)
    s_sample = "_sampleMantid"
    with h5py.File(f_nexus) as fid:
        components = fid["entry1"]["instrument"]["components"]
        l_key_sample = [hh for hh in components.keys() if s_sample in hh]
        if len(l_key_sample) != 0:
            sample = components[l_key_sample[0]]
            sample_position = sample["Position"][()]
            da_sample = sc.DataGroup({
                "position":sc.vector(value=sample_position, unit="m"),
                "omega": sc.scalar(
                    d_simulation_param.get("sample_omega", 0.0), unit="deg."
                    ).to(unit="rad", copy=False),
                "chi": sc.scalar(
                    d_simulation_param.get("sample_chi", 0.0), unit="deg."
                    ).to(unit="rad", copy=False),
                "phi": sc.scalar(
                    d_simulation_param.get("sample_phi", 0.0), unit="deg."
                    ).to(unit="rad", copy=False),
                "offset": sc.vector(value=[0.0, 0.0, 0.0], unit="m"),
            })
            
            dg_out["sample"] = da_sample
    return dg_out


def _report_cut(bank, n_raw, w_raw, reduced, columns, omega_found, omega_deg):
    """Say how many McStas events the voxelization.py segments keep.

    The McStas plates are rectangular; the real segments are the trapezoids of
    voxelization.py (Iurii, 28 Sep 2026: that is the reference, the CODA
    detector_faces mesh is outdated).  Events outside are dropped here, before
    anything else sees them - this makes the number visible (plan section 97).
    """
    n_kept = reduced.shape[0]
    w_kept = float(reduced[:, columns.index("p")].sum()) if n_kept else 0.0
    print("      bank %s: %d of %d McStas events inside the voxelization.py "
          "segments (%.2f %%, weight %.2f %%), %s_casette_omega %.3f deg"
          % (bank, n_kept, n_raw, 100.0*n_kept/max(n_raw, 1),
             100.0*w_kept/w_raw if w_raw > 0 else 0.0, bank, omega_deg))
    if not omega_found:
        print("      WARNING: %s_casette_omega is not in the McStas parameters; "
              "0 deg was used for the segment tilt, which is almost certainly "
              "not what McStas simulated" % bank)


def read_detector_a_from_nexus(f_nexus: str):
    dg_out = sc.DataGroup()
    s_detector_a = "_arm_da"
    d_simulation_param = simulation_params_to_dict(f_nexus)
    with h5py.File(f_nexus) as fid:
        components = fid["entry1"]["instrument"]["components"]
        simulation_param = fid["entry1"]["simulation"]["Param"]
        data = fid["entry1"]["data"]  #

        gamma = float(d_simulation_param.get("da_gamma", 0.))
        casette_omega = float(d_simulation_param.get("A_casette_omega", 0))

        l_key_detector = [hh for hh in components.keys() if s_detector_a in hh]

        if len(l_key_detector) != 0:
            detector = components[l_key_detector[0]]
            detector_position = detector["Position"][()]

        l_detector_a_key = [
            key
            for i_key, key in enumerate(data.keys())
            if "A_abs_logger_dat_list" in key
        ]

        if len(l_detector_a_key) != 0:
            s_key = l_detector_a_key[0]
            data_events = data[s_key]["events"][()]
            columns = s_key.split("_")[5:]
            n_raw = data_events.shape[0]
            w_raw = float(data_events[:, columns.index("p")].sum()) if n_raw else 0.0

            data_events, np_id, _, _, _, _, detector = (
                voxelization.voxelization_of_mcstas_events_for_detector_a(
                    data_events,
                    numpy.radians(casette_omega),
                )
            )
            _report_cut("A", n_raw, w_raw, data_events, columns,
                        "A_casette_omega" in d_simulation_param, casette_omega)

            l_param = s_key.split("_")[5:]
            ind_p = l_param.index("p")
            ind_x = l_param.index("x")
            ind_z = l_param.index("z")
            ind_t = l_param.index("t")

            da = sc.DataArray(
                data=sc.array(
                    dims=["event"],
                    values=data_events[:, ind_p],
                    variances=(data_events[:, ind_p] ** 2),
                ),
                coords={
                    "position": sc.vector(detector_position, unit="m"),
                    "event_position_local_mcstas": sc.vectors(
                        dims=[
                            "event",
                        ],
                        values=data_events[:, ind_x : (ind_z + 1)],
                        unit="m",
                    ),
                    "detector_number": sc.array(
                        dims=["event"],
                        values=np_id,
                    ),
                    "toa": sc.array(
                        dims=["event"], values=data_events[:, ind_t], unit="s"
                    ),
                    "casette_omega": sc.scalar(casette_omega, unit="deg.").to(
                        unit="rad", copy=False
                    ),
                    "gamma": sc.scalar(gamma, unit="deg.").to(
                        unit="rad", copy=False
                    ),
                    "ID_0": sc.scalar(detector.n_id_0, dtype=int),
                    "N_vs": sc.scalar(detector.N_vs, dtype=int),
                    "N_a": sc.scalar(detector.N_a, dtype=int),
                    "N_c": sc.scalar(detector.N_c, dtype=int),
                    "r_d": sc.scalar(detector.r_d, dtype=float, unit="m"),
                    "r_vs": sc.scalar(detector.r_vs, dtype=float, unit="m"),
                    "a_t": sc.scalar(detector.a_t, dtype=float, unit="m"),
                    "b_t": sc.scalar(detector.b_t, dtype=float, unit="m"),
                    "a_b": sc.scalar(detector.a_b, dtype=float, unit="m"),
                    "b_b": sc.scalar(detector.b_b, dtype=float, unit="m"),
                    "casette_delta_gamma": sc.scalar(
                        detector.delta_gamma_vs, dtype=float, unit="rad"
                    ),
                },
            )
            if "U0" in l_param:
                # pulse emission time of the event (s), k / 14 Hz: the
                # converter takes the pulse of each event from here
                da.coords["pulse_time"] = sc.array(
                    dims=["event"], values=data_events[:, l_param.index("U0")],
                    unit="s")
            da = da.group('detector_number')
            # da = da.rename_dims({'voxel_ID': 'detector_number'})
            dg_out["detector_a"] = da
    return dg_out


def read_detector_b_from_nexus(f_nexus: str):
    dg_out = sc.DataGroup()
    s_detector_b = "_arm_db"
    d_simulation_param = simulation_params_to_dict(f_nexus)
    with h5py.File(f_nexus) as fid:
        components = fid["entry1"]["instrument"]["components"]
        simulation_param = fid["entry1"]["simulation"]["Param"]
        data = fid["entry1"]["data"]  #

        gamma = float(d_simulation_param.get("db_gamma",0.))
        casette_omega = float(d_simulation_param.get("B_casette_omega",0.))

        l_key_detector = [hh for hh in components.keys() if s_detector_b in hh]

        if len(l_key_detector) != 0:
            detector = components[l_key_detector[0]]
            detector_position = detector["Position"][()]

        l_detector_b_key = [
            key
            for i_key, key in enumerate(data.keys())
            if "B_abs_logger_dat_list" in key
        ]

        if len(l_detector_b_key) != 0:
            s_key = l_detector_b_key[0]
            data_events = data[s_key]["events"][()]
            columns = s_key.split("_")[5:]
            n_raw = data_events.shape[0]
            w_raw = float(data_events[:, columns.index("p")].sum()) if n_raw else 0.0

            data_events, np_id, _, _, _, _, detector = (
                voxelization.voxelization_of_mcstas_events_for_detector_b(
                    data_events,
                    numpy.radians(casette_omega),
                )
            )
            _report_cut("B", n_raw, w_raw, data_events, columns,
                        "B_casette_omega" in d_simulation_param, casette_omega)

            l_param = s_key.split("_")[5:]
            ind_p = l_param.index("p")
            ind_x = l_param.index("x")
            ind_z = l_param.index("z")
            ind_t = l_param.index("t")

            da = sc.DataArray(
                data=sc.array(
                    dims=["event"],
                    values=data_events[:, ind_p],
                    variances=(data_events[:, ind_p] ** 2),
                ),
                coords={
                    "position": sc.vector(detector_position, unit="m"),
                    "event_position_local_mcstas": sc.vectors(
                        dims=[
                            "event",
                        ],
                        values=data_events[:, ind_x : (ind_z + 1)],
                        unit="m",
                    ),
                    "detector_number": sc.array(
                        dims=["event"],
                        values=np_id,
                    ),
                    "toa": sc.array(
                        dims=["event"], values=data_events[:, ind_t], unit="s"
                    ),
                    "casette_omega": sc.scalar(casette_omega, unit="deg.").to(
                        unit="rad", copy=False
                    ),
                    "gamma": sc.scalar(gamma, unit="deg.").to(
                        unit="rad", copy=False
                    ),
                    "ID_0": sc.scalar(detector.n_id_0, dtype=int),
                    "N_vs": sc.scalar(detector.N_vs, dtype=int),
                    "N_a": sc.scalar(detector.N_a, dtype=int),
                    "N_c": sc.scalar(detector.N_c, dtype=int),
                    "r_d": sc.scalar(detector.r_d, dtype=float, unit="m"),
                    "r_vs": sc.scalar(detector.r_vs, dtype=float, unit="m"),
                    "a_t": sc.scalar(detector.a_t, dtype=float, unit="m"),
                    "b_t": sc.scalar(detector.b_t, dtype=float, unit="m"),
                    "a_b": sc.scalar(detector.a_b, dtype=float, unit="m"),
                    "b_b": sc.scalar(detector.b_b, dtype=float, unit="m"),
                    "casette_delta_gamma": sc.scalar(
                        detector.delta_gamma_vs, dtype=float, unit="rad"
                    ),
                },
            )
            if "U0" in l_param:
                # pulse emission time of the event (s), k / 14 Hz: the
                # converter takes the pulse of each event from here
                da.coords["pulse_time"] = sc.array(
                    dims=["event"], values=data_events[:, l_param.index("U0")],
                    unit="s")
            da = da.group('detector_number')
            # da = da.rename_dims({'voxel_ID': 'detector_number'})
            dg_out["detector_b"] = da

    return dg_out


def read_monitor_1_from_nexus(f_nexus: str):
    dg_out = sc.DataGroup()
    return dg_out


def read_monitor_2_from_nexus(f_nexus:str):
    dg_out = sc.DataGroup()
    d_components = read_component_positions_from_nexus(f_nexus)
    if "tof_egs2_1_plot" in d_components.keys():  # cave monitor
        data_monitor = d_components["tof_egs2_1_plot"]
        da = sc.DataArray(
            data=sc.array(
                dims=["counts"],
                values=data_monitor["data"],
                variances=(data_monitor["errors"] ** 2),
            ),
            coords={
                "position": sc.vector(
                    value=d_components["components"]["tof_egs2_1"]["position"], unit="m"
                ),
                "toa": sc.array(
                    dims=["counts"],
                    values=data_monitor["time_of_flight"],
                    unit="micros",
                ).to(unit="s", copy=False),
            },
        )
        dg_out["cave_monitor"] = da
        return dg_out

    # the analytical-detector instrument (Nov 2026) has no tof_egs2_1; its
    # beam monitor is monitor_at_sample, a Monitor_nD "t" 3 mm before the
    # sample (5 x 5 mm, time of flight in s)
    with h5py.File(f_nexus, "r") as fid:
        data = fid["entry1"]["data"]
        keys = [k for k in data.keys()
                if k.startswith("monitor_at_sample") and "TOF__s_" in data[k]]
        if keys:
            group = data[keys[0]]
            short = {"_".join(k.split("_")[1:]): k
                     for k in fid["entry1"]["instrument"]["components"].keys()}
            position = fid["entry1"]["instrument"]["components"][
                short["monitor_at_sample"]]["Position"][()] \
                if "monitor_at_sample" in short else numpy.zeros(3)
            da = sc.DataArray(
                data=sc.array(dims=["counts"], values=group["data"][()],
                              variances=group["errors"][()] ** 2),
                coords={
                    "position": sc.vector(value=position, unit="m"),
                    "toa": sc.array(dims=["counts"],
                                    values=group["TOF__s_"][()], unit="s"),
                },
            )
            dg_out["cave_monitor"] = da
            dg_out["cave_monitor_name"] = "monitor_at_sample"
    return dg_out


def read_component_positions_from_nexus(f_nexus: str):
    dg_out = {}

    with h5py.File(f_nexus) as fid:
        components = fid["entry1"]["instrument"]["components"]
        l_components = components.keys()

        data = fid["entry1"]["data"]  #
        l_data = data.keys()
        l_component_data_names = take_component_data_names(
            l_components, l_data
        )
        for component_name, data_name in l_component_data_names:
            component = components[component_name]
            data_component = data[data_name]

            dg_out[data_name] = read_data_component_to_dict(
                component, data_component
            )
            dg_out[data_name]["component_name"] = component_name

        d_components = {}
        for component_name in l_components:
            component = components[component_name]
            d_component = get_type_position_rotation_of_component(component)
            component_name_short = "_".join(component_name.split("_")[1:])
            d_components[component_name_short] = d_component
        dg_out["components"] = d_components

        if "arm_egs2" in d_components.keys():
            dg_out["tp_position"] = sc.vector(
                value=d_components["arm_egs2"]["position"], unit="m"
            )

    return dg_out




def read_magic_from_nexus(f_nexus) -> sc.DataArray:

    dg_magic = sc.DataGroup()
    dg_magic["delta_L"] = sc.scalar(0.0, unit="m")
    dg_magic["delta_t"] = sc.scalar(3.0, unit="ms").to(unit="s", copy=False)

    d_components = read_component_positions_from_nexus(f_nexus)

    dg_magic.update(read_source_from_nexus(f_nexus))
    dg_magic.update(read_sample_from_nexus(f_nexus))
    dg_magic.update(read_detector_a_from_nexus(f_nexus))
    dg_magic.update(read_detector_b_from_nexus(f_nexus))
    dg_magic.update(read_monitor_1_from_nexus(f_nexus))
    dg_magic.update(read_monitor_2_from_nexus(f_nexus))

    # if "arm_egs2" in d_components.keys():
    #     dg_magic["tp_position"] = sc.vector(
    #         value=d_components["arm_egs2"]["position"], unit="m"
    #     )
    if 'tp_position' in d_components.keys():
        dg_magic["tp_position"] = d_components["tp_position"]
    return dg_magic


# def read_h5_to_dict(
#     f_nexus,
#     s_source: str = "_sourceMantid",
#     s_sample: str = "_sampleMantid",
#     s_detector_a: str = "_arm_da",
#     s_detector_b: str = "_arm_db",
#     flag_voxelization: bool = True,
# ):
#     d_out = {}
#     delta_L_deafault = sc.scalar(0.0, unit="m")
#     delta_t_default = sc.scalar(3.0, unit="ms").to(unit="s", copy=False)
#     with h5py.File(f_nexus) as fid:
#         components = fid["entry1"]["instrument"]["components"]
#         l_key_source = [hh for hh in components.keys() if s_source in hh]

#         l_key_sample = [hh for hh in components.keys() if s_sample in hh]

#         l_key_detector = [hh for hh in components.keys() if s_detector_a in hh]
#         l_key_detector_b = [
#             hh for hh in components.keys() if s_detector_b in hh
#         ]

#         l_components = components.keys()

#         flag_source = False
#         if len(l_key_sample) != 0:
#             source = components[l_key_sample[0]]
#             source_position = source["Position"][()]
#             flag_source = True

#         flag_sample = False
#         if len(l_key_sample) != 0:
#             sample = components[l_key_sample[0]]
#             sample_position = sample["Position"][()]
#             flag_sample = True

#         flag_detector = False
#         if len(l_key_detector) != 0:
#             detector = components[l_key_detector[0]]
#             detector_position = detector["Position"][()]
#             detector_rotation = detector["Rotation"][()]
#             flag_detector = True

#         flag_detector_b = False
#         if len(l_key_detector_b) != 0:
#             detector_b = components[l_key_detector_b[0]]
#             flag_detector_b = True

#         data = fid["entry1"]["data"]  #
#         l_data = data.keys()
#         l_component_data_names = take_component_data_names(
#             l_components, l_data
#         )
#         for component_name, data_name in l_component_data_names:
#             component = components[component_name]
#             data_component = data[data_name]

#             d_out[data_name] = read_data_component_to_dict(
#                 component, data_component
#             )
#             d_out[data_name]["component_name"] = component_name

#         d_components = {}
#         for component_name in l_components:
#             component = components[component_name]
#             d_component = get_type_position_rotation_of_component(component)
#             component_name_short = "_".join(component_name.split("_")[1:])
#             d_components[component_name_short] = d_component
#         d_out["components"] = d_components

#         simulation_param = fid["entry1"]["simulation"]["Param"]
#         d_simulation_param = {}
#         for s_key in simulation_param.keys():
#             try:
#                 d_simulation_param[s_key] = float(
#                     simulation_param[s_key][()][0].decode("ascii")
#                 )
#             except:
#                 pass
#         d_out["simulation_parameters"] = d_simulation_param

#         sample_omega = d_simulation_param.get("sample_omega", 0.0)
#         sample_chi = d_simulation_param.get("sample_chi", 0.0)
#         sample_phi = d_simulation_param.get("sample_phi", 0.0)
#         da_gamma = d_simulation_param.get("da_gamma", 0.0)
#         da_casette_omega = d_simulation_param.get("A_casette_omega", 0.0)

#         db_gamma = d_simulation_param.get("db_gamma", 0.0)
#         db_casette_omega = d_simulation_param.get("B_casette_omega", 0.0)

#         # neutron_up = simulation_param["isFlip"][()]
#         l_detector_a_key = [
#             key
#             for i_key, key in enumerate(l_data)
#             if "A_abs_logger_dat_list" in key
#         ]
#         l_detector_b_key = [
#             key
#             for i_key, key in enumerate(l_data)
#             if "B_abs_logger_dat_list" in key
#         ]

#         if len(l_detector_a_key) > 0:
#             s_key = l_detector_a_key[0]
#             data_events = data[s_key]["events"][()]
#             if flag_voxelization:
#                 data_events, np_id, _, _, _, _ = (
#                     voxelization.voxelization_of_mcstas_events_for_detector_a(
#                         data_events,
#                         numpy.radians(da_casette_omega),
#                     )
#                 )

#             l_param = s_key.split("_")[5:]
#             ind_p = l_param.index("p")
#             ind_x = l_param.index("x")
#             ind_z = l_param.index("z")
#             ind_t = l_param.index("t")

#             da = sc.DataArray(
#                 data=sc.array(
#                     dims=["event"],
#                     values=data_events[:, ind_p],
#                     variances=(data_events[:, ind_p] ** 2),
#                 ),
#                 coords={
#                     # "detector_radius": sc.scalar(detector_radius, unit="m"),
#                     "delta_L": delta_L_deafault,
#                     "delta_t": delta_t_default,
#                     "sample_offset": sc.vector([0.0, 0.0, 0.0], unit="m"),
#                     "voxel_ID": sc.array(
#                         dims=["event"],
#                         values=np_id,
#                     ),
#                     "detector_position": sc.vector(
#                         detector_position, unit="m"
#                     ),
#                     "detector_event_position_local_mcstas": sc.vectors(
#                         dims=[
#                             "event",
#                         ],
#                         values=data_events[:, ind_x : (ind_z + 1)],
#                         unit="m",
#                     ),
#                     "toa": sc.array(
#                         dims=["event"], values=data_events[:, ind_t], unit="s"
#                     ),
#                     "da_casette_omega": sc.scalar(
#                         da_casette_omega, unit="deg."
#                     ).to(unit="rad", copy=False),
#                     "da_gamma": sc.scalar(da_gamma, unit="deg.").to(
#                         unit="rad", copy=False
#                     ),
#                     "sample_omega": sc.scalar(sample_omega, unit="deg.").to(
#                         unit="rad", copy=False
#                     ),
#                     "sample_chi": sc.scalar(sample_chi, unit="deg.").to(
#                         unit="rad", copy=False
#                     ),
#                     "sample_phi": sc.scalar(sample_phi, unit="deg.").to(
#                         unit="rad", copy=False
#                     ),
#                 },
#             )

#             if flag_voxelization:
#                 da.coords["voxel_ID_detector_a"] = sc.array(
#                     dims=["event"],
#                     values=np_id,
#                 )

#             if "arm_w6" in d_components.keys():
#                 da.coords["source_position"] = sc.vector(
#                     value=d_components["arm_w6"]["position"], unit="m"
#                 )
#             elif flag_source:
#                 da.coords["source_position"] = sc.vector(
#                     value=source_position, unit="m"
#                 )

#             if "arm_egs2" in d_components.keys():
#                 da.coords["tp_position"] = sc.vector(
#                     value=d_components["arm_egs2"]["position"], unit="m"
#                 )
#             if flag_sample:
#                 da.coords["ideal_sample_position"] = sc.vector(
#                     sample_position, unit="m"
#                 )

#             d_out["data_event"] = da
#         if "tof_egs2_1_plot" in d_out.keys():  # cave monitor
#             data_monitor = d_out["tof_egs2_1_plot"]
#             da = sc.DataArray(
#                 data=sc.array(
#                     dims=["counts"],
#                     values=data_monitor["data"],
#                     variances=(data_monitor["errors"] ** 2),
#                 ),
#                 coords={
#                     "source_position": sc.vector(
#                         value=d_components["arm_w6"]["position"], unit="m"
#                     ),
#                     "tp_position": sc.vector(
#                         value=d_components["arm_egs2"]["position"], unit="m"
#                     ),
#                     "cave_monitor_position": sc.vector(
#                         value=d_components["tof_egs2_1"]["position"], unit="m"
#                     ),
#                     "delta_L": delta_L_deafault,
#                     "delta_t": delta_t_default,
#                     "toa": sc.array(
#                         dims=["counts"],
#                         values=data_monitor["time_of_flight"],
#                         unit="micros",
#                     ).to(unit="s", copy=False),
#                 },
#             )
#             d_out["data_cave_monitor"] = da
#     return d_out


def take_component_data_names(l_component, l_data):
    l_res = []
    for component_name in l_component:
        hh = "_".join(component_name.split("_")[1:])
        for data_name in l_data:
            if data_name.startswith(hh):
                l_res.append((component_name, data_name))
    return l_res


def read_data_component_to_dict(component, data_component):
    component_type = get_component_type(component)
    if component_type == "PSD_monitor":
        d_out = read_psd_to_dict(component, data_component)
    elif component_type == "DivPos_monitor":
        d_out = read_divpos_to_dict(component, data_component)
    elif component_type == "TOF_monitor":
        d_out = read_tof_to_dict(component, data_component)
    elif component_type == "Union_abs_logger_nD":
        d_out = read_union_abs_logger_to_dict(component, data_component)
    elif "events" in data_component and "data" not in data_component:
        # event list of a Monitor_nD (the analytic detector writes its
        # events with Monitor_nD "list all"): no histogram to read
        d_out = read_union_abs_logger_to_dict(component, data_component)
    else:
        d_out = read_common_to_dict(component, data_component)
    return d_out


def read_psd_to_dict(component, data_component):
    d_out = read_common_to_dict(component, data_component)
    if "X_position__cm_" in data_component.keys():
        d_out["X_position"] = data_component["X_position__cm_"][()]
    if "Y_position__cm_" in data_component.keys():
        d_out["Y_position"] = data_component["Y_position__cm_"][()]
    if "X_divergence__deg_" in data_component.keys():
        d_out["X_divergence"] = data_component["X_divergence__deg_"][()]
    if "Y_divergence__deg_" in data_component.keys():
        d_out["Y_divergence"] = data_component["Y_divergence__deg_"][()]
    return d_out


def read_divpos_to_dict(component, data_component):
    d_out = read_common_to_dict(component, data_component)
    d_out["divergence"] = data_component["divergence__deg_"][()]
    d_out["pos"] = data_component["pos__m_"][()]
    return d_out


def read_tof_to_dict(component, data_component):
    d_out = read_common_to_dict(component, data_component)
    d_out["time_of_flight"] = data_component["Time_of_flight___gms_"][()]
    return d_out


def read_union_abs_logger_to_dict(component, data_component):
    """Read info about events."""
    d_out = {}
    # CHANGED (Nov 2026): the event list is read where it is used
    # (read_detector_*); here only its shape - reading 1e7 x 9 values three
    # times for the component positions cost ~10 s per file
    d_out["events_shape"] = data_component["events"].shape
    return d_out


def read_common_to_dict(component, data_component):
    values = data_component["data"][()]
    errors = data_component["errors"][()]
    ncount = data_component["ncount"][()]
    d_component = get_type_position_rotation_of_component(component)
    d_out = {
        "data": values,
        "errors": errors,
        "ncount": ncount,
    }
    d_out.update(d_component)
    return d_out


def get_component_type(component):
    component_type = component["Component_type"][()][0].decode("ascii")
    return component_type


def get_type_position_rotation_of_component(component):
    component_type = get_component_type(component)
    position = component["Position"][()]
    rotation = component["Rotation"][()]
    d_out = {
        "component_type": component_type,
        "position": position,
        "rotation": rotation,
    }
    return d_out
