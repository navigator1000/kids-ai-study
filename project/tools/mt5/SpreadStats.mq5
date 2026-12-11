//+------------------------------------------------------------------+
//| SpreadStats.mq5                                                   |
//| Spread statistics from the broker's tick history, by JST hour.    |
//| Results: Experts tab (summary) and MQL5\Files\spread_stats.csv.   |
//| spread % = (ask - bid) / ((ask + bid) / 2) * 100                  |
//| One sample per minute (first tick of each minute).                |
//+------------------------------------------------------------------+
#property script_show_inputs

input string InpSymbols = "ETHUSD,SOLUSD,BTCUSD"; // Symbols (same names as Market Watch)
input int    InpDays    = 30;                     // Days to look back

double Quant(const double &x[], const double q)
  {
   int n = ArraySize(x);
   if(n == 0)
      return(0.0);
   int i = (int)MathFloor(q * (n - 1));
   return(x[i]);
  }

void OnStart()
  {
   string syms[];
   int ns = StringSplit(InpSymbols, ',', syms);
   long gmt_off = (long)TimeTradeServer() - (long)TimeGMT();   // server time minus GMT (seconds)
   long now = (long)TimeTradeServer();
   int fh = FileOpen("spread_stats.csv", FILE_WRITE | FILE_CSV | FILE_ANSI, ',');
   if(fh == INVALID_HANDLE)
     {
      Print("Cannot open the file: ", GetLastError());
      return;
     }
   FileWrite(fh, "symbol", "days", "group", "jst_hour", "minutes", "median_pct", "p90_pct", "max_pct", "median_price");
   for(int s = 0; s < ns; s++)
     {
      string sym = syms[s];
      StringTrimLeft(sym);
      StringTrimRight(sym);
      if(!SymbolSelect(sym, true))
        {
         Print(sym, ": symbol not found (check the name in Market Watch)");
         continue;
        }
      double sp[];
      double px[];
      int hr[];
      int we[];
      int cnt = 0;
      for(int d = InpDays; d >= 1; d--)
        {
         ulong from_ms = (ulong)(now - (long)d * 86400) * 1000;
         ulong to_ms   = (ulong)(now - (long)(d - 1) * 86400) * 1000;
         MqlTick ticks[];
         int got = -1;
         for(int tr = 0; tr < 3 && got <= 0; tr++)
           {
            got = CopyTicksRange(sym, ticks, COPY_TICKS_INFO, from_ms, to_ms);
            if(got <= 0)
               Sleep(500);
           }
         if(got <= 0)
            continue;
         long last_min = -1;
         for(int i = 0; i < got; i++)
           {
            long mn = (long)ticks[i].time / 60;
            if(mn == last_min)
               continue;
            last_min = mn;
            double b = ticks[i].bid;
            double a = ticks[i].ask;
            if(b <= 0.0 || a < b)
               continue;
            MqlDateTime dt;
            TimeToStruct((datetime)((long)ticks[i].time - gmt_off + 9 * 3600), dt);
            ArrayResize(sp, cnt + 1, 50000);
            ArrayResize(px, cnt + 1, 50000);
            ArrayResize(hr, cnt + 1, 50000);
            ArrayResize(we, cnt + 1, 50000);
            sp[cnt] = (a - b) / ((a + b) / 2.0) * 100.0;
            px[cnt] = a - b;
            hr[cnt] = dt.hour;
            we[cnt] = (dt.day_of_week == 0 || dt.day_of_week == 6) ? 1 : 0;
            cnt++;
           }
        }
      if(cnt == 0)
        {
         Print(sym, ": no tick history");
         continue;
        }
      // group: all days / weekday (Mon-Fri, JST) / weekend (Sat-Sun, JST); hour -1 = whole day
      for(int g = 0; g < 3; g++)
        {
         string gname = (g == 0 ? "all" : (g == 1 ? "weekday" : "weekend"));
         for(int h = -1; h < 24; h++)
           {
            double x[];
            double u[];
            int k = 0;
            for(int i = 0; i < cnt; i++)
              {
               if(g == 1 && we[i] == 1)
                  continue;
               if(g == 2 && we[i] == 0)
                  continue;
               if(h >= 0 && hr[i] != h)
                  continue;
               ArrayResize(x, k + 1, 50000);
               ArrayResize(u, k + 1, 50000);
               x[k] = sp[i];
               u[k] = px[i];
               k++;
              }
            if(k == 0)
               continue;
            ArraySort(x);
            ArraySort(u);
            string hname = (h < 0 ? "all" : IntegerToString(h));
            FileWrite(fh, sym, InpDays, gname, hname, k, DoubleToString(Quant(x, 0.5), 4), DoubleToString(Quant(x, 0.9), 4),
                      DoubleToString(x[k - 1], 4), DoubleToString(Quant(u, 0.5), 5));
            if(h < 0 || (g == 1 && (h == 5 || h == 8 || h == 12 || h == 22)))
               PrintFormat("%s %s JST %s : median %.3f%%  p90 %.3f%%  (%d min)", sym, gname, hname, Quant(x, 0.5), Quant(x, 0.9), k);
           }
        }
     }
   FileClose(fh);
   Print("Saved to MQL5\\Files\\spread_stats.csv");
  }
//+------------------------------------------------------------------+
