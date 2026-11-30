/* ============================================================
   TRIATHLON PERFORMANCE ANALYTICS - DATABASE SCHEMA
   DBI202 - Group Project
   Cập nhật: thêm AthleteType (Athletes) và CountryType (Countries)
   ============================================================ */

IF DB_ID('TriathlonDB') IS NULL
BEGIN
    CREATE DATABASE TriathlonDB;
END
GO

USE TriathlonDB;
GO

IF OBJECT_ID('dbo.vw_Athlete_Performance', 'V') IS NOT NULL
    DROP VIEW dbo.vw_Athlete_Performance;
GO

IF OBJECT_ID('dbo.Country_Performance', 'U') IS NOT NULL
    DROP TABLE dbo.Country_Performance;
IF OBJECT_ID('dbo.Performance_Summary', 'U') IS NOT NULL
    DROP TABLE dbo.Performance_Summary;
IF OBJECT_ID('dbo.Yearly_Trend', 'U') IS NOT NULL
    DROP TABLE dbo.Yearly_Trend;
IF OBJECT_ID('dbo.Results', 'U') IS NOT NULL
    DROP TABLE dbo.Results;
IF OBJECT_ID('dbo.Athletes', 'U') IS NOT NULL
    DROP TABLE dbo.Athletes;
IF OBJECT_ID('dbo.Races', 'U') IS NOT NULL
    DROP TABLE dbo.Races;
IF OBJECT_ID('dbo.Countries', 'U') IS NOT NULL
    DROP TABLE dbo.Countries;
GO

/* ============================================================
   1. TRANSACTIONAL TABLES
   ============================================================ */

/* ---------- 1.1 Countries ---------- */
CREATE TABLE dbo.Countries (
    CountryISO   VARCHAR(5)   NOT NULL,
    CountryName  VARCHAR(100) NOT NULL,
    -- NEW: phân loại quốc gia dựa trên mã ISO gốc
    --   Sovereign   : mã quốc gia hợp lệ thông thường
    --   Neutral     : NEU - VĐV chủ động không công khai quốc tịch
    --   Unspecified : XXX / NULL - mã quốc gia không xác định
    CountryType  VARCHAR(20)  NOT NULL
        CONSTRAINT DF_Countries_CountryType DEFAULT ('Sovereign'),
    CONSTRAINT PK_Countries PRIMARY KEY (CountryISO),
    CONSTRAINT CK_Countries_CountryType
        CHECK (CountryType IN ('Sovereign', 'Neutral', 'Unspecified'))
);
GO

/* ---------- 1.2 Athletes ---------- */
CREATE TABLE dbo.Athletes (
    AthleteID    INT          NOT NULL,
    Gender       VARCHAR(10)  NULL,
    AgeGroup     VARCHAR(20)  NULL,
    AgeBand      INT          NULL,
    -- NEW: phân loại VĐV dựa trên AgeGroup gốc
    --   Age-Group    : VĐV phong trào/nghiệp dư
    --   Professional : từ MPRO/FPRO
    --   Relay        : đội thi tiếp sức, từ MRELAY/FRELAY/RELAY
    AthleteType  VARCHAR(20)  NOT NULL
        CONSTRAINT DF_Athletes_AthleteType DEFAULT ('Age-Group'),
    CountryISO   VARCHAR(5)   NULL,
    CONSTRAINT PK_Athletes PRIMARY KEY (AthleteID),
    CONSTRAINT CK_Athletes_AthleteType
        CHECK (AthleteType IN ('Age-Group', 'Professional', 'Relay')),
    CONSTRAINT FK_Athletes_Countries FOREIGN KEY (CountryISO)
        REFERENCES dbo.Countries (CountryISO)
);
GO

/* ---------- 1.3 Races ---------- */
CREATE TABLE dbo.Races (
    RaceID         INT          NOT NULL,
    EventYear      INT          NOT NULL,
    EventLocation  VARCHAR(150) NULL,
    CONSTRAINT PK_Races PRIMARY KEY (RaceID)
);
GO

/* ---------- 1.4 Results (bảng trung tâm) ---------- */
CREATE TABLE dbo.Results (
    ResultID          BIGINT        NOT NULL,
    RaceID            INT           NOT NULL,
    AthleteID         INT           NOT NULL,
    SwimTime          FLOAT         NULL,
    Transition1Time   FLOAT         NULL,
    BikeTime          FLOAT         NULL,
    Transition2Time   FLOAT         NULL,
    RunTime           FLOAT         NULL,
    FinishTime        FLOAT         NULL,
    SwimRatio         DECIMAL(5,2)  NULL,
    BikeRatio         DECIMAL(5,2)  NULL,
    RunRatio          DECIMAL(5,2)  NULL,
    TransitionRatio   DECIMAL(5,2)  NULL,
    PercentileRank    DECIMAL(5,2)  NULL,
    CONSTRAINT PK_Results PRIMARY KEY (ResultID),
    CONSTRAINT FK_Results_Races FOREIGN KEY (RaceID)
        REFERENCES dbo.Races (RaceID),
    CONSTRAINT FK_Results_Athletes FOREIGN KEY (AthleteID)
        REFERENCES dbo.Athletes (AthleteID)
);
GO

/* ============================================================
   2. SUMMARY TABLES
   ============================================================ */

CREATE TABLE dbo.Country_Performance (
    CountryISO         VARCHAR(5)    NOT NULL,
    EventYear          INT           NOT NULL,
    AthleteCount       INT           NULL,
    ParticipationRate  DECIMAL(5,2)  NULL,
    AvgFinishTime      FLOAT         NULL,
    SuccessRate        DECIMAL(5,2)  NULL,
    CountryRank        INT           NULL,
    CONSTRAINT PK_Country_Performance PRIMARY KEY (CountryISO, EventYear),
    CONSTRAINT FK_CountryPerf_Countries FOREIGN KEY (CountryISO)
        REFERENCES dbo.Countries (CountryISO)
);
GO

CREATE TABLE dbo.Performance_Summary (
    EventYear      INT           NOT NULL,
    Gender         VARCHAR(10)   NOT NULL,
    AgeGroup       VARCHAR(20)   NOT NULL,
    -- NEW: cho phép tách riêng thống kê theo AthleteType trong summary
    AthleteType    VARCHAR(20)   NOT NULL
        CONSTRAINT DF_PerfSummary_AthleteType DEFAULT ('Age-Group'),
    AvgFinishTime  FLOAT         NULL,
    AvgSwimTime    FLOAT         NULL,
    AvgBikeTime    FLOAT         NULL,
    AvgRunTime     FLOAT         NULL,
    AvgSwimRatio   DECIMAL(5,2)  NULL,
    AvgBikeRatio   DECIMAL(5,2)  NULL,
    AvgRunRatio    DECIMAL(5,2)  NULL,
    CONSTRAINT PK_Performance_Summary PRIMARY KEY (EventYear, Gender, AgeGroup, AthleteType)
);
GO

CREATE TABLE dbo.Yearly_Trend (
    EventYear           INT     NOT NULL,
    AvgFinishTime       FLOAT   NULL,
    AvgSwimTime         FLOAT   NULL,
    AvgBikeTime         FLOAT   NULL,
    AvgRunTime          FLOAT   NULL,
    AvgTransitionTime   FLOAT   NULL,
    CONSTRAINT PK_Yearly_Trend PRIMARY KEY (EventYear)
);
GO

/* ============================================================
   3. INDEXING STRATEGY
   ============================================================ */
CREATE INDEX idx_eventyear      ON dbo.Races   (EventYear);
CREATE INDEX idx_gender         ON dbo.Athletes(Gender);
CREATE INDEX idx_agegroup       ON dbo.Athletes(AgeGroup);
CREATE INDEX idx_country        ON dbo.Athletes(CountryISO);
CREATE INDEX idx_athletetype    ON dbo.Athletes(AthleteType);
CREATE INDEX idx_countrytype    ON dbo.Countries(CountryType);
CREATE INDEX idx_finishtime     ON dbo.Results (FinishTime);
CREATE INDEX idx_percentilerank ON dbo.Results (PercentileRank);
GO

/* ============================================================
   4. ANALYTICAL VIEW: vw_Athlete_Performance
   ============================================================ */
CREATE OR ALTER VIEW dbo.vw_Athlete_Performance AS
SELECT
    a.AthleteID,
    a.Gender,
    a.AgeGroup,
    a.AgeBand,
    a.AthleteType,          -- NEW

    c.CountryISO,
    c.CountryName,
    c.CountryType,          -- NEW
    CASE
        WHEN c.CountryISO IN ('USA','CAN','MEX') THEN 'North America'
        WHEN c.CountryISO IN ('BRA','ARG','CHL','COL','PER') THEN 'South America'
        WHEN c.CountryISO IN ('GBR','FRA','DEU','ESP','ITA','NLD','BEL',
                               'SWE','NOR','DNK','CHE','AUT','POL','IRL',
                               'PRT','FIN') THEN 'Europe'
        WHEN c.CountryISO IN ('CHN','JPN','KOR','IND','THA','VNM','SGP',
                               'MYS','PHL','IDN') THEN 'Asia'
        WHEN c.CountryISO IN ('AUS','NZL') THEN 'Oceania'
        WHEN c.CountryISO IN ('ZAF','EGY','MAR','KEN','NGA') THEN 'Africa'
        WHEN c.CountryType IN ('Neutral','Unspecified') THEN 'N/A'   -- NEW
        ELSE 'Other'
    END AS Continent,

    r.RaceID,
    r.EventYear,
    r.EventLocation,

    res.SwimTime,
    res.BikeTime,
    res.RunTime,
    res.FinishTime,

    res.SwimRatio,
    res.BikeRatio,
    res.RunRatio,
    res.TransitionRatio,
    res.PercentileRank
FROM dbo.Results res
    INNER JOIN dbo.Athletes  a ON res.AthleteID = a.AthleteID
    INNER JOIN dbo.Races     r ON res.RaceID    = r.RaceID
    LEFT  JOIN dbo.Countries c ON a.CountryISO  = c.CountryISO;
GO
