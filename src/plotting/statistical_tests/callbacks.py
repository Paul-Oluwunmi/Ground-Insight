"""
Callbacks for Statistical Analysis Dashboard
"""

import dash
from dash import dcc, html, no_update
from dash.dependencies import Input, Output, State, ALL
import polars as pl
import plotly.graph_objects as go
from .components import create_dropdowns
from .plotting import create_box_plot

# Global variables (set by main function)
wells = []
data = None


def register_callbacks(app, data_df, well_columns):
    """Register all callbacks for the application."""
    global wells, data
    wells = well_columns
    data = data_df
    
    @app.callback(
        Output('dropdown-container', 'children'),
        [Input('num-selections-slider', 'value')]
    )
    def update_dropdowns(num_selections):
        well_options = [{'label': well, 'value': well} for well in wells]
        return create_dropdowns(num_selections, well_options)
    
    @app.callback(
        Output({'type': 'year-dropdown', 'index': ALL}, 'options'),
        [Input({'type': 'well-dropdown', 'index': ALL}, 'value')]
    )
    def update_year_options(selected_wells):
        year_options_list = []
        
        for i, well in enumerate(selected_wells):
            if well:
                # Filter data to only get years with actual data for this well
                available_years = (
                    data
                    .filter(
                        pl.col(well).is_not_null()
                    )
                    .get_column('Year')
                    .unique()
                    .to_list()
                )
                
                # Only create options for years that have data
                if available_years:
                    year_options = [
                        {'label': year, 'value': year} 
                        for year in sorted(available_years)
                    ]
                else:
                    year_options = []
            else:
                year_options = []
            
            year_options_list.append(year_options)
        
        return year_options_list

    @app.callback(
        Output({'type': 'month-dropdown', 'index': ALL}, 'options'),
        [Input({'type': 'well-dropdown', 'index': ALL}, 'value'),
         Input({'type': 'year-dropdown', 'index': ALL}, 'value')]
    )
    def update_month_options(selected_wells, selected_years):
        month_options_list = []
        
        for i, (well, year) in enumerate(zip(selected_wells, selected_years)):
            if well and year:
                # Filter data using polars expressions to only get months with actual data
                available_months = (
                    data
                    .filter(
                        (pl.col('Year') == int(year)) &
                        pl.col(well).is_not_null()
                    )
                    .get_column('Month')
                    .unique()
                    .to_list()
                )
                
                # Only create options for months that have data
                if available_months:
                    month_options = [
                        {'label': month, 'value': month} 
                        for month in sorted(available_months, 
                                        key=lambda x: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                                                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'].index(x))
                    ]
                else:
                    month_options = []
            else:
                month_options = []
            
            month_options_list.append(month_options)
        
        return month_options_list

    @app.callback(
        [Output({'type': 'year-dropdown', 'index': ALL}, 'value'),
         Output({'type': 'month-dropdown', 'index': ALL}, 'value')],
        [Input({'type': 'well-dropdown', 'index': ALL}, 'value')],
        [State({'type': 'year-dropdown', 'index': ALL}, 'value'),
         State({'type': 'month-dropdown', 'index': ALL}, 'value')]
    )
    def reset_selections_when_well_changes(selected_wells, current_years, current_months):
        """Reset year and month selections only for wells that changed."""
        ctx = dash.callback_context
        
        # Handle initial load or no inputs
        if not ctx.inputs or len(ctx.inputs) == 0:
            return current_years, current_months
        
        # Find which well changed
        well_changed = False
        changed_index = None
        
        for input_item in ctx.inputs:
            if isinstance(input_item, dict) and 'well-dropdown' in input_item:
                well_changed = True
                changed_index = input_item.get('index')
                break
        
        if well_changed and changed_index is not None:
            # Only reset the year and month for the changed well
            new_years = current_years.copy() if current_years else [None] * len(selected_wells)
            new_months = current_months.copy() if current_months else [None] * len(selected_wells)
            
            if changed_index < len(new_years):
                new_years[changed_index] = None
                new_months[changed_index] = None
            
            return new_years, new_months
        
        return current_years, current_months

    @app.callback(
        Output('plot-container', 'children'),
        [Input('update-button', 'n_clicks')],
        [State('num-selections-slider', 'value'),
        State({'type': 'well-dropdown', 'index': ALL}, 'value'),
        State({'type': 'year-dropdown', 'index': ALL}, 'value'),
        State({'type': 'month-dropdown', 'index': ALL}, 'value')]
    )
    def update_plot(n_clicks, num_selections, wells_selected, years_selected, months_selected):
        if not n_clicks:
            return no_update
        
        try:
            if not all(wells_selected) or not all(years_selected) or not all(months_selected):
                return dcc.Graph(figure=go.Figure())
            
            datasets = []
            valid_selections = []
            
            # Add box plots for each selection
            for i in range(len(wells_selected)):
                if wells_selected[i] and years_selected[i] and months_selected[i]:
                    well_data = (
                        data
                        .filter(
                            (pl.col('Year') == int(years_selected[i])) &
                            (pl.col('Month') == months_selected[i])
                        )
                        .get_column(wells_selected[i])
                        .drop_nulls()
                        .to_numpy()
                    )
                    
                    if len(well_data) > 0:
                        valid_selections.append(i)
                        month_abbr = months_selected[i][:3]
                        year_abbr = str(years_selected[i])[2:]
                        x_label = f"{wells_selected[i]}\n({month_abbr}-{year_abbr})"
                        if wells_selected.count(wells_selected[i]) > 1:
                            x_label = f"{x_label} ({i+1})"
                        
                        datasets.append({
                            'label': x_label,
                            'data': well_data,
                            'index': len(valid_selections) - 1
                        })
            
            if len(datasets) >= 2:
                return create_box_plot(datasets, wells_selected, years_selected, months_selected)
            else:
                return dcc.Graph(figure=go.Figure())
            
        except Exception as e:
            print(f"Error in update_plot: {str(e)}")
            import traceback
            traceback.print_exc()
            return dcc.Graph(figure=go.Figure())

    @app.callback(
        Output("mv-target", "options"),
        Input("mv-features", "value"),
    )
    def sync_mv_target_options(features):
        feats = features or []
        # Target should be a groundwater well (not rainfall alone as only option)
        opts = [{"label": f, "value": f} for f in feats if f != "mm_Rain"]
        if not opts:
            opts = [{"label": w, "value": w} for w in wells]
        return opts

    @app.callback(
        [
            Output("mv-results", "children"),
            Output("mv-status", "children"),
        ],
        Input("mv-run-button", "n_clicks"),
        State("mv-features", "value"),
        State("mv-target", "value"),
        State("mv-corr-method", "value"),
        prevent_initial_call=True,
    )
    def run_multivariate(n_clicks, features, target, corr_method):
        if not n_clicks:
            return no_update, no_update

        from src.multivariate import (
            build_feature_matrix,
            correlation_matrix,
            ols_regression,
            partial_correlation_matrix,
            rank_by_correlation,
            run_pca,
            stepwise_r2_forward,
        )
        from .multivariate_figures import (
            correlation_heatmap,
            pca_loadings_figure,
            pca_scree_figure,
            regression_residual_figure,
        )
        from .multivariate_tables import (
            alignment_summary,
            feature_rank_table,
            regression_table,
            stepwise_table,
        )

        features = features or []
        if len(features) < 2:
            msg = html.Span(
                "Select at least two variables.",
                style={"color": "#c0392b", "fontWeight": "bold"},
            )
            return html.Div(), msg

        if target and target not in features:
            features = list(features) + [target]

        try:
            aligned = build_feature_matrix(data, features, freq="D", min_complete_rows=30)
            if not aligned.get("ok"):
                msg = html.Span(
                    aligned.get("message", "Alignment failed"),
                    style={"color": "#c0392b", "fontWeight": "bold"},
                )
                return html.Div(), msg

            cols = aligned["columns"]
            matrix = aligned["matrix"]
            method = corr_method or "pearson"
            if method == "partial":
                corr = partial_correlation_matrix(matrix, cols)
            else:
                corr = correlation_matrix(matrix, cols, method=method)

            # Ensure target is among aligned columns
            if target not in cols:
                target = cols[0]

            fit = ols_regression(matrix, cols, target)
            pca = run_pca(matrix, cols)
            ranks = rank_by_correlation(matrix, cols, target, method="pearson")
            steps = stepwise_r2_forward(matrix, cols, target, min_r2_gain=0.01)

            blocks = [
                alignment_summary(aligned),
                dcc.Graph(figure=correlation_heatmap(corr)),
                regression_table(fit),
            ]
            if fit.get("ok"):
                blocks.append(dcc.Graph(figure=regression_residual_figure(fit)))
            if pca.get("ok"):
                blocks.extend(
                    [
                        dcc.Graph(figure=pca_scree_figure(pca)),
                        dcc.Graph(figure=pca_loadings_figure(pca)),
                    ]
                )
            else:
                blocks.append(
                    html.P(
                        pca.get("message", "PCA unavailable"),
                        style={"color": "#7f8c8d"},
                    )
                )
            blocks.append(feature_rank_table(ranks))
            blocks.append(stepwise_table(steps))

            status = html.Span(
                (
                    f"Multivariate OK — n={aligned['n']}, p={aligned['p']}, "
                    f"corr={method}"
                    + (
                        f", adj-R²={fit['adj_r2']:.3f}"
                        if fit.get("ok")
                        else ""
                    )
                ),
                style={"color": "#27ae60", "fontWeight": "bold"},
            )
            return html.Div(blocks), status
        except Exception as exc:
            import traceback

            traceback.print_exc()
            return html.Div(), html.Span(
                str(exc), style={"color": "#c0392b", "fontWeight": "bold"}
            )

    @app.callback(
        [
            Output("rgw-results", "children"),
            Output("rgw-status", "children"),
        ],
        Input("rgw-run-button", "n_clicks"),
        State("rgw-well", "value"),
        State("rgw-max-lag", "value"),
        prevent_initial_call=True,
    )
    def run_rainfall_response(n_clicks, well, max_lag):
        if not n_clicks:
            return no_update, no_update

        from src.hydrology import analyse_rainfall_groundwater_response
        from .response_figures import (
            response_correlation_figure,
            response_summary_table,
            response_series_figure,
        )

        if not well:
            return html.Div(), html.Span(
                "Select a groundwater well.",
                style={"color": "#c0392b", "fontWeight": "bold"},
            )
        if "mm_Rain" not in data.columns:
            return html.Div(), html.Span(
                "mm_Rain not found — load rainfall or publish Env Data first.",
                style={"color": "#c0392b", "fontWeight": "bold"},
            )

        try:
            result = analyse_rainfall_groundwater_response(
                data,
                well,
                rainfall_column="mm_Rain",
                max_lag_days=int(max_lag or 60),
            )
            if not result.get("ok"):
                return html.Div(), html.Span(
                    result.get("message", "Response analysis failed"),
                    style={"color": "#c0392b", "fontWeight": "bold"},
                )

            blocks = [
                response_summary_table(result),
                dcc.Graph(figure=response_correlation_figure(result)),
                dcc.Graph(figure=response_series_figure(result)),
            ]
            xcorr = result["cross_correlation"]
            peak_r = xcorr.get("peak_correlation")
            if peak_r is not None and peak_r == peak_r:
                msg = (
                    f"Response OK — {result['n_days']} days, "
                    f"peak lag={xcorr.get('peak_lag')} d, r={float(peak_r):.3f}"
                )
            else:
                msg = f"Response OK — {result['n_days']} days"
            status = html.Span(msg, style={"color": "#27ae60", "fontWeight": "bold"})
            return html.Div(blocks), status
        except Exception as exc:
            import traceback

            traceback.print_exc()
            return html.Div(), html.Span(
                str(exc), style={"color": "#c0392b", "fontWeight": "bold"}
            )

